#pragma once
// Superopt-only. The graph owns every captured device address. Neither VM
// refs nor borrowed arena subspans nor their descriptors enter any capture.
namespace {
struct LayerGraph {
    Patches inputs;
    poseidon::benchmark::s2c_first::CudaGraphReplay replay;
};

class LayerGraphs {
    // The upstream replay helper warms a private RMM pool per executable,
    // captures on gpu_execution_stream(), uploads and warm-replays the graph.
    // Keep these pools alive until *all* synchronous calls have drained.
    std::vector<std::unique_ptr<LayerGraph>> owned;
    std::vector<LayerGraph *> sites;

    static bool same(const GpuCiphertextMeta &x, const GpuCiphertextMeta &y) {
        return x.parms_id == y.parms_id && x.scale == y.scale && x.correction_factor == y.correction_factor &&
               x.is_ntt_form == y.is_ntt_form && x.degree == y.degree && x.q_count == y.q_count &&
               x.p_count == y.p_count && x.component_count == y.component_count;
    }
public:
    LayerGraph &at(size_t index) const { return *sites.at(index); }

    void prepare(Network &net, const BaselineSession &s) {
        const auto start = Clock::now();
        ensure(sites.empty() && net.layers.size() == 66, "expected a fresh graph bank");
        // Only these two operators have identical code, keys and constants at
        // every occurrence. Never share convolutions just because shapes match.
        std::map<std::string, size_t> reusable;
        std::vector<size_t> unique;
        for (size_t i = 0; i < net.layers.size(); ++i) {
            const auto &l = net.layers[i];
            if (l.kind == "boot" || l.kind == "relu") {
                auto [it, first] = reusable.emplace(l.kind, i);
                if (!first) {
                    const auto &prev = net.layers[it->second];
                    ensure(l.inputs.size() == 1 && same(prev.inputs[0], l.inputs[0]) && same(prev.output, l.output),
                           "incompatible shared graph metadata");
                    sites.push_back(sites[it->second]);
                    continue;
                }
            }
            unique.push_back(i);
            owned.push_back(std::make_unique<LayerGraph>());
            sites.push_back(owned.back().get());
        }
        ensure(owned.size() == 31, "unexpected number of operator graphs");
        auto copy = [&](const CT &x) {
            CT y;
            s.eval.drop_modulus(x, y, x.meta.parms_id); // same-level owned copy
            return y;
        };
        // Seed warmup/capture with real ciphertexts, in a separate untimed
        // eager pass. Do not mutate either client's encrypted input patches.
        for (const auto &p : net.first_input) at(0).inputs.push_back(std::make_shared<CT>(copy(*p)));
        net.forward(net.first_input, false, [&](size_t site, const CT &x, const CT &skip) {
            auto &in = at(site).inputs;
            if (!in.empty()) return;
            in.push_back(std::make_shared<CT>(copy(x)));
            if (!skip.empty()) in.push_back(std::make_shared<CT>(copy(skip)));
        });
        sync_gpu();
        for (auto site : unique) {
            auto &g = at(site);
            const auto &l = net.layers[site];
            ensure(g.inputs.size() == l.inputs.size(), "incomplete graph inputs");
            for (size_t j = 0; j < l.inputs.size(); ++j)
                ensure(same(g.inputs[j]->meta, l.inputs[j]), "bad graph input metadata");
            std::cout << "GRAPH_CAPTURE site=" << site << " kind=" << l.kind << " index=" << l.index << std::endl;
            g.replay.prepare([&] {
                // evaluate consumes its CT arguments. Copy inside the captured
                // stream, so that the addresses filled on each replay survive.
                auto y = site == 0 ? net.run_stem(g.inputs) :
                    net.evaluate(l.kind, l.index, copy(*g.inputs[0]), g.inputs.size() == 2 ? copy(*g.inputs[1]) : CT{});
                ensure(same(y.meta, l.output), "bad graph output metadata");
                return y;
            });
        }
        std::cout << "SETUP operator_graphs=" << owned.size() << " sites=" << sites.size()
                  << " prepare_ms=" << elapsed(start) << std::endl;
    }
};
} // namespace
