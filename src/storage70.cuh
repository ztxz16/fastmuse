// SM70 physical placement for the checkpoint and operator workspace.
// The two planning passes must advance exactly the same logical offsets.
static bool voltaFour() {
    const char *mode = std::getenv("FASTMUSE_VOLTA_TP4");
    return mode && mode[0] == '1' && !mode[1];
}

VoltaStorage::VoltaStorage() : four(voltaFour()) {
}
VoltaStorage::~VoltaStorage() {
    if (host)
        cudaFreeHost(host);
}

// Only release complete pages. Keep any neighbouring tensor on a shared page.
std::pair<size_t, size_t> VoltaStorage::packedTail(size_t start, size_t bytes) {
    return {(start + bytes / 16 * 13 + Page - 1) & ~(Page - 1), (start + bytes) & ~(Page - 1)};
}

void *VoltaStorage::take(size_t &used, void *base, size_t count, size_t bytes, bool fp8, bool bf16) {
    // A TP weight arena starts with the sharded head, optionally after
    // the embedding. Workspace tensors can have the same size as a
    // projection and must keep the engine's original offsets.
    if (!base && four && bf16 && count == size_t(Vocab / 2) * H && (used == 0 || (embedding && used == Embed)))
        projections = true;

    // Only the TP2 projection allocations contain a second shard. Align
    // their midpoints so the original tensor remains virtually contiguous.
    bool split = projections &&
                 (((fp8 || bf16) &&
                   (count == size_t(H / 2) * Q || count == size_t(F) * H || count == size_t(H / 2) * F)) ||
                  (fp8 && count == size_t(Packed / 2) * H) ||
                  (bf16 && (count == size_t(Vocab / 2) * H || count == size_t(H / 2) * H * DraftLayers ||
                            count == size_t(DraftQKV / 2) * H || count == size_t(Dynamic / 2) * H)));
    size_t start = used;
    if (split) {
        size_t middle = (used + bytes / 2 + Page - 1) & ~(Page - 1);
        used = (middle + bytes / 2 + Page - 1) & ~(Page - 1);
        if (!base)
            shards.emplace_back(middle, used);
        start = middle - bytes / 2;
    } else {
        used += bytes;
    }
    if (!base && bf16)
        record(start, count);
    if (host)
        return resolve(base, start);
    return base ? static_cast<char *>(base) + start : nullptr;
}

// The embedding and both DFlash codebooks are sparse table lookups.
// Under memory pressure keep those tables in mapped host memory.
void VoltaStorage::record(size_t start, size_t count) {
    if (start == 0 && count == size_t(Vocab) * H)
        embedding = true;
    if (embedding && !four && start == Embed && count == size_t(Vocab) * H) {
        fullHead = true;
        shards.emplace_back(packedTail(0, Embed));
    }
    if (fullHead &&
        (count == size_t(2) * F * H || count == size_t(F) * H || (bookCount == 2 && count == size_t(H) * Q)))
        shards.emplace_back(packedTail(start - Embed - bookCount * Book, count * sizeof(B)));
    if (embedding && count == size_t(Vocab) * Rank && bookCount < 2)
        books[bookCount++] = start;
}
void VoltaStorage::allocate(void **base, size_t bytes) {
    if (projections) {
        map(base, bytes);
        return;
    }
    bytes = reserve(bytes);
    if (host)
        map(base, bytes);
    else
        GPU(cudaMalloc(base, bytes));
}
size_t VoltaStorage::reserve(size_t bytes) {
    if (!embedding || !fullHead)
        return bytes;
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    if (bytes <= free)
        return bytes;
    size_t sparse = Embed + bookCount * Book;
    require(bytes - sparse < free, "Insufficient SM70 memory for dense weights");
    GPU(cudaHostAlloc(reinterpret_cast<void **>(&host), sparse, cudaHostAllocMapped | cudaHostAllocPortable));
    return bytes - sparse;
}
char *VoltaStorage::resolve(void *base, size_t start) const {
    if (!start)
        return host;
    size_t skip = Embed;
    for (size_t i = 0; i < bookCount; ++i) {
        if (start == books[i])
            return host + skip;
        if (start > books[i])
            skip += Book;
    }
    return static_cast<char *>(base) + start - skip;
}

namespace {
void driverCheck(CUresult result) {
    if (result == CUDA_SUCCESS)
        return;
    const char *error = nullptr;
    cuGetErrorString(result, &error);
    require(false, error ? error : "SM70 virtual memory error");
}
} // namespace

void VoltaStorage::map(void **base, size_t bytes) {
    int owner, count;
    GPU(cudaGetDevice(&owner));
    GPU(cudaGetDeviceCount(&count));
    require(host || (owner < 2 && count == 4),
            "TP4 needs four visible devices with the first two as attention ranks");
    size_t total = (bytes + Page - 1) & ~(Page - 1);
    CUdeviceptr start;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, owner};
    size_t unit;
    driverCheck(cuMemGetAllocationGranularity(&unit, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    require(Page % unit == 0, "Unsupported Volta GPU page size");
    driverCheck(cuMemAddressReserve(&start, total, Page, 0, 0));
    auto mapRange = [&](size_t end, int device) {
        if (end == mapped)
            return;
        prop.location.id = device;
        CUmemGenericAllocationHandle handle;
        driverCheck(cuMemCreate(&handle, end - mapped, &prop, 0));
        CUresult status = cuMemMap(start + mapped, end - mapped, 0, handle, 0);
        cuMemRelease(handle);
        driverCheck(status);
        mapped = end;
    };
    try {
        // On a single device these mapping boundaries let us release
        // complete tail pages after packing the head or draft matrices.
        for (auto [middle, end] : shards) {
            mapRange(middle, owner);
            mapRange(end, host ? owner : owner + 2);
        }
        mapRange(total, owner);
        CUmemAccessDesc permissions[4]{};
        const int devices = host ? 1 : 4;
        for (int i = 0; i < devices; ++i) {
            permissions[i].location = {CU_MEM_LOCATION_TYPE_DEVICE, host ? owner : i};
            permissions[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        driverCheck(cuMemSetAccess(start, total, permissions, devices));
    } catch (...) {
        if (mapped)
            cuMemUnmap(start, mapped);
        cuMemAddressFree(start, total);
        mapped = 0;
        throw;
    }
    *base = reinterpret_cast<void *>(start);
}
void VoltaStorage::unmap(void *base) {
    auto start = reinterpret_cast<CUdeviceptr>(base);
    if (host) {
        CUmemLocation location{};
        GPU(cudaGetDevice(&location.id));
        location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        size_t prev = 0;
        for (auto [begin, end] : shards) {
            if (prev < begin)
                driverCheck(cuMemUnmap(start + prev, begin - prev));
            unsigned long long flags = 0;
            if (cuMemGetAccess(&flags, &location, start + begin) == CUDA_SUCCESS && flags != 0)
                driverCheck(cuMemUnmap(start + begin, end - begin));
            prev = end;
        }
        if (prev < mapped)
            driverCheck(cuMemUnmap(start + prev, mapped - prev));
    } else {
        driverCheck(cuMemUnmap(start, mapped));
    }
    driverCheck(cuMemAddressFree(start, mapped));
    mapped = 0;
}

// One 8 x 64 tile per warp. A lane owns 16 consecutive weights of
// one output row. Each of the three component arrays is coalesced.
struct alignas(16) PackedTile {
    uint4 low[32];
    uint2 exponent[32];
    uint16_t sign[32];
};
static_assert(sizeof(PackedTile) == 8 * 64 * 13 / 8);

// BF16 values with exponents below 100 round to signed zero at the
// FP16 multiply. The remaining weights use at most 5 exponent bits
// after rebiasing. Preserve every sign and significand, including the
// low exponent bit in the original low byte. Validate before release.
__global__ void encodePacked(const uint16_t *src, uint8_t *dst, int *invalid, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 raw = reinterpret_cast<const uint4 *>(src)[i];
    unsigned exponent = 0, sign = 0, low[2]{};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned v = reinterpret_cast<uint16_t *>(&raw)[j];
        int high = ((v >> 8) & 127) - 50;
        if (high > 15)
            atomicExch(invalid, 1);
        low[j >> 2] |= (v & 255) << ((j & 3) * 8);
        exponent |= unsigned(max(high, 0)) << ((j & 3) * 8 + (j >> 2) * 4);
        sign |= (v >> 15) << j;
    }
    int row = i * 8 / k, col = i * 8 % k;
    auto &tile = reinterpret_cast<PackedTile *>(dst)[(row / 8) * (k / 64) + col / 64];
    int lane = (row & 3) + ((row & 4) << 2) + ((col & 48) >> 2);
    int part = 2 * lane + (i & 1);
    reinterpret_cast<uint2 *>(tile.low)[part] = make_uint2(low[0], low[1]);
    reinterpret_cast<unsigned *>(tile.exponent)[part] = exponent;
    reinterpret_cast<uint8_t *>(tile.sign)[part] = sign;
}

template <size_t elements, int K = H> static void compactMatrix(Device &d, B *matrix, bool releasePages) {
    constexpr int stripe = (2 << 20) / (K * 8) * (K * 8);
    constexpr size_t stripeBytes = stripe * sizeof(B);
    static_assert(elements % (8 * K) == 0 && (8 * K) % 2048 == 0);
    char *scratch = nullptr;
    GPU(cudaMalloc(&scratch, stripeBytes + sizeof(int)));
    int *invalid = reinterpret_cast<int *>(scratch + stripeBytes);
    GPU(cudaMemsetAsync(invalid, 0, sizeof(int), d.stream));
    for (size_t start = 0; start < elements; start += stripe) {
        int size = std::min(size_t(stripe), elements - start);
        GPU(cudaMemcpyAsync(scratch, matrix + start, size * sizeof(B), cudaMemcpyDeviceToDevice, d.stream));
        encodePacked<<<size / 2048, 256, 0, d.stream>>>(reinterpret_cast<const uint16_t *>(scratch),
                                                        reinterpret_cast<uint8_t *>(matrix) + start / 8 * 13,
                                                        invalid, K);
    }
    int status;
    GPU(cudaMemcpyAsync(&status, invalid, sizeof(int), cudaMemcpyDeviceToHost, d.stream));
    GPU(cudaStreamSynchronize(d.stream));
    GPU(cudaFree(scratch));
    require(!status, "SM70 compact weight exponent outside supported range");
    if (!releasePages) {
        constexpr size_t packed = elements / 8 * 13;
        GPU(cudaMemsetAsync(reinterpret_cast<char *>(matrix) + packed, 0, elements * sizeof(B) - packed,
                            d.stream));
        GPU(cudaStreamSynchronize(d.stream));
        return;
    }
    auto [begin, end] = VoltaStorage::packedTail(reinterpret_cast<size_t>(matrix), elements * sizeof(B));
    driverCheck(cuMemUnmap(begin, end - begin));
}
