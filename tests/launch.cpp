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
    auto fp8 = r;
    fp8.kv = "fp8";
    auto compact = search<Muse>(fp8, w, gpu, host);
    require(!compact.empty(), "missing FP8 KV plan");
    const auto &plan = compact.front();
    // Only the 13 global target layers shrink. Local and draft windows are unchanged.
    require(plan.dtype == "fp8" && plan.kv + 104 == plans.front().kv && plan.draft == plans.front().draft,
            "FP8 KV budget mismatch");
    mapped.apply<Muse>(argc, argv, dir, "18321", Muse::name, fp8, compact, 0);
    require(arg("--kv-cache-dtype") == "fp8", "missing native FP8 KV argument");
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
