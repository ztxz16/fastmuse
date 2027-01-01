#include "launch_policy.h"

// Test the same parser, planner and native argument mapping without a GPU.
int main() try {
    using namespace fhlaunch;
    char exe[] = "fastmuse", dir[] = "model", prompt[] = "--prompt", dry[] = "--dry-run";
    char context[] = "--context", length[] = "8K", numeric[] = "8192";
    char *native[] = {exe, dir, prompt, dry};
    char *legacy[] = {exe, dir, context, numeric};
    char *unified[] = {exe, dir, context, length, dry};
    require(!cli::unified(4, native) && !cli::unified(4, legacy), "legacy CLI detection");
    require(cli::unified(5, unified), "unified CLI detection");
    cli::Options opts(5, unified, Muse::name);
    require(opts.dry && cli::quantity("--context", "8k") == 8192, "CLI context units");

    Weights w;
    w.maxContext = 131072;
    w.fixed = 30000;
    w.draftLimit = 7;
    w.draftDir = "draft";
    w.draft = 1500;
    Request r(parse(R"({"schema":1,"sm":120,"gpu_mib":65536,"host_mib":8192,"context":8192,
                      "concurrency":2,"prefix_cache":"on","speculative":"dflash2","draft_tokens":7})"));
    r.sm = Muse::sm;
    Size gpu = 0, host = 0;
    auto plans = search<Muse>(r, w, gpu, host);
    require(!plans.empty(), "missing plan");
    auto &p = plans.front();
    require(p.context == 8192 && p.batch == 2 && p.width == 7 && p.prefix && p.method == "dflash2" &&
                p.parallel == "single" && p.memory == "strict" && p.dtype == "bf16" && p.precision == "fp8",
            "unexpected plan");
    int argc = 5;
    char **argv = unified;
    Args mapped;
    mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, r, plans, 0);
    auto arg = [&](const string &flag) {
        auto i = std::find(mapped.storage.begin(), mapped.storage.end(), flag);
        require(i != mapped.storage.end() && i + 1 != mapped.storage.end(), "missing option " + flag);
        return *(i + 1);
    };
    require(argv[argc] == nullptr && arg("--serve") == "18321" && arg("--model-name") == "fastmuse" &&
                arg("--batch") == "2" && arg("--draft") == "draft" && arg("--lookahead") == "7",
            "native argument mismatch");
    auto has = [&](const string &flag) {
        return std::find(mapped.storage.begin(), mapped.storage.end(), flag) != mapped.storage.end();
    };
    require(has("--prefix") && !has("--no-prefix") &&
                (Muse::sm >= 75 ? arg("--cache-ram") != "0" : !has("--cache-ram")),
            "prefix defaults");
    auto off = r;
    off.prefix = "off";
    auto withoutCache = search<Muse>(off, w, gpu, host);
    require(!withoutCache.empty() && withoutCache.front().host < p.host, "prefix budget");
    mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, off, withoutCache, 0);
    require(has("--no-prefix") && !has("--prefix") && !has("--cache-ram"), "explicit prefix opt-out");
    auto fp8 = r;
    fp8.kv = "fp8";
    if (Muse::sm >= 75) {
        auto compact = search<Muse>(fp8, w, gpu, host);
        require(!compact.empty(), "missing FP8 KV plan");
        const auto &plan = compact.front();
        // Only the 13 global target layers shrink. Local and draft windows are unchanged.
        require(plan.dtype == "fp8" && plan.kv + 104 == plans.front().kv && plan.draft == plans.front().draft,
                "FP8 KV budget mismatch");
        mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, fp8, compact, 0);
        require(arg("--kv-cache-dtype") == "fp8", "missing native FP8 KV argument");
    } else {
        bool rejected = false;
        try {
            Muse::check(fp8, w);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "SM70 accepted FP8 KV");
    }
    auto checkDraft = [&](Request request) {
        auto choices = search<Muse>(request, w, gpu, host);
        mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, request, choices, 0);
        return choices.front().width;
    };
    auto automatic = r;
    automatic.width = 0;
    require(checkDraft(automatic) == 7 && arg("--lookahead") == "auto:7", "automatic draft cap");
    automatic.spec = "off";
    require(checkDraft(automatic) == 0 &&
                std::find(mapped.storage.begin(), mapped.storage.end(), "--lookahead") == mapped.storage.end(),
            "unexpected draft arguments");
    auto longRequest = automatic;
    longRequest.context = cli::quantity("--context", "1m");
    longRequest.batch = 1;
    longRequest.chunk = 8192;
    bool rejected = false;
    try {
        search<Muse>(longRequest, w, gpu, host);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "1M request with 128K weights");
    auto longWeights = w;
    longWeights.maxContext = fastmuse::MaxContext;
    auto longPlans = search<Muse>(longRequest, longWeights, gpu, host);
    // 13 full layers at 1M and 39 local layers at 2048 + 8192, 1 KiB per token per layer.
    require(!longPlans.empty() && longPlans.front().context == 1048576 &&
                longPlans.front().kv == 13 * 1024 + 39 * 10 && longPlans.front().width == 0,
            "1M windowed KV plan");
    longRequest.spec = "dflash2";
    longPlans = search<Muse>(longRequest, longWeights, gpu, host);
    require(!longPlans.empty() && longPlans.front().context == 1048576 &&
                longPlans.front().width == 7 && longPlans.front().draft == longWeights.draft + 720,
            "1M DFlash2 ring and features");
    constexpr auto fallback = Muse::sm == 75 ? "a8" : "bf16";
    for (const auto *format : {"int4", "nvfp4", "gguf"}) {
        auto variant = w;
        variant.quantMethod = format;
        auto choices = search<Muse>(automatic, variant, gpu, host);
        require(!choices.empty() && choices.front().precision == (variant.quantMethod == "gguf" ? fallback : "auto"),
                "unexpected default precision");
        auto forced = automatic;
        forced.precision = "fp8";
        bool invalid = false;
        try {
            Muse::check(forced, variant);
        } catch (const std::invalid_argument &) {
            invalid = true;
        }
        require(invalid, "incompatible precision accepted");
    }
    auto gg = w;
    gg.quantMethod = "gguf";
    gg.preferredPrecision = "a8";
    auto activation = [&](Request request, const char *expected) {
        auto choices = search<Muse>(request, gg, gpu, host);
        require(!choices.empty() && choices.front().precision == expected, "wrong GGUF precision");
        mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, request, choices, 0);
        require(std::count(mapped.storage.begin(), mapped.storage.end(), "--gguf-a8") ==
                    (choices.front().precision == "a8"), "wrong GGUF activation flag");
        require(std::count(mapped.storage.begin(), mapped.storage.end(), "--no-gguf-a8") ==
                    (choices.front().precision == "bf16"), "wrong GGUF BF16 flag");
    };
    activation(automatic, Muse::sm == 120 ? "a8" : fallback);
    auto largerBatch = automatic;
    largerBatch.batch = 3;
    activation(largerBatch, fallback);
    if (Muse::sm >= 75) {
        auto fp8Kv = automatic;
        fp8Kv.kv = "fp8";
        activation(fp8Kv, fallback);
    }
    auto selected = automatic;
    selected.precision = "bf16";
    activation(selected, "bf16");
    gg.preferredPrecision.clear();
    activation(automatic, fallback);
    selected.precision = "a8";
    activation(selected, "a8");
    try {
        search<Muse>(selected, w, gpu, host);
        return 1;
    } catch (const std::invalid_argument &) {
    }
    auto pair = automatic;
    pair.cards = 2;
    auto w8 = w;
    w8.quantMethod = "w8a8";
    w8.draftLimit = 0;
    bool accepted = false;
    try {
        auto choices = search<Muse>(pair, w8, gpu, host);
        accepted = !choices.empty() && choices.front().parallel == "tp";
        if (accepted) {
            mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, pair, choices, 0);
            require(arg("--tp") == "1", "missing W8A8 TP peer");
        }
    } catch (const std::invalid_argument &) {
        if (Muse::sm == 75) throw;
    }
    require(accepted == (Muse::sm == 75), "W8A8 requires an SM75 TP pair");

    r.budget = 1;
    require(search<Muse>(r, w, gpu, host).empty() && gpu > 0, "missing budget shortfall");
    r.cards = 2;
    try {
        Muse::check(r, w);
    } catch (const std::invalid_argument &) {
        return 0;
    }
    throw std::runtime_error("managed TP2 should be rejected");
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
