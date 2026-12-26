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

void *VoltaStorage::take(size_t &used, void *base, size_t count, size_t bytes, bool fp8, bool bf16,
                         bool packedShard) {
    // A TP weight arena starts with the sharded head, optionally after
    // the embedding. Workspace tensors can have the same size as a
    // projection and must keep the engine's original offsets.
    if (!base && four &&
        (packedShard ||
         (bf16 && count == size_t(Vocab / 2) * H && (used == 0 || (embedding && used == Embed)))))
        projections = true;

    // Only the TP2 projection allocations contain a second shard. Align
    // their midpoints so the original tensor remains virtually contiguous.
    bool split = projections &&
                 (packedShard ||
                  ((fp8 || bf16) &&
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
    if (embedding && !four && start == Embed && count == size_t(Vocab) * H)
        fullHead = true;
    if (embedding && count == size_t(Vocab) * Rank && bookCount < 2)
        books[bookCount++] = start;
}
void VoltaStorage::allocate(void **base, size_t bytes) {
    if (projections) {
        map(base, bytes);
        return;
    }
    bytes = reserve(bytes);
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
    require(owner < 2 && count == 4, "TP4 needs four visible devices with the first two as attention ranks");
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
        for (auto [middle, end] : shards) {
            mapRange(middle, owner);
            mapRange(end, owner + 2);
        }
        mapRange(total, owner);
        CUmemAccessDesc permissions[4]{};
        for (int i = 0; i < 4; ++i) {
            permissions[i].location = {CU_MEM_LOCATION_TYPE_DEVICE, i};
            permissions[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        }
        driverCheck(cuMemSetAccess(start, total, permissions, 4));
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
    driverCheck(cuMemUnmap(start, mapped));
    driverCheck(cuMemAddressFree(start, mapped));
    mapped = 0;
}
