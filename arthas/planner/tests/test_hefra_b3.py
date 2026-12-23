import json

import pytest

from arthas.planner.b3 import adaptive, plan_from_openai, run_pair
from arthas.planner.llm.base import Reply
from arthas.planner.llm.openai_compat import OpenAICompatClient


@pytest.mark.parametrize("times,expected,rule", [
    ([110, 100], 1, "min2"),
    ([100, 110], 0, "min2"),
    ([100, 100], 0, "min2"),
    ([111, 100, 105], 2, "median3"),
    ([100, 140, 150], 1, "median3"),
    ([140, 100, 170], 0, "median3"),
])
def test_whole_network_adaptive_timing(times, expected, rule):
    sequence = iter(times)
    result = adaptive(lambda: {"wall_ns": next(sequence), "passed": True})
    assert result["rule"] == rule
    assert result["selected_index"] == expected
    assert result["latency_ms"] == times[expected] / 1e6
    assert len(result["samples"]) == len(times)


@pytest.mark.parametrize("passed,latency", [(False, 10), (True, 0), (True, -3)])
def test_invalid_measurement_is_never_selected(passed, latency):
    with pytest.raises(ValueError):
        adaptive(lambda: {"passed": passed, "wall_ns": latency})


def test_openai_choice_is_applied_to_both_cases(tmp_path, monkeypatch):
    def complete(self, request):
        assert "dummy-secret" not in request.input
        assert "gpu9" not in request.input
        return Reply(text='{"transfer":"host","coalesce":false,"hypothesis":"test"}', model="test")

    monkeypatch.setattr(OpenAICompatClient, "complete", complete)
    key = tmp_path / "key"
    key.write_text("dummy-secret\n")
    plan = plan_from_openai(key)
    assert "dummy-secret" not in json.dumps(plan)
    requests = []
    sequence = iter([11, 110, 100, 12, 500, 410, 420])

    class Client:
        def call(self, name, args):
            if name == "b3_info":
                value = {"gpus": ["gpu3", "gpu4"]}
            elif name == "b3_prepare":
                requests.append(args)
                value = {"segments": [{}] * 7}
            else:
                assert name == "b3_invoke"
                value = {"wall_ns": next(sequence), "execution_ns": 1, "max_abs_error": 0, "passed": True}
            return {"ok": True, "result": value}

    state = run_pair(Client(), plan, tmp_path)
    assert requests == [{"gpus": ["gpu3"], "transport": None, "pack_slabs": False},
                        {"gpus": ["gpu3", "gpu4"], "transport": "host_staged", "pack_slabs": False}]
    assert state["speedup"] == pytest.approx(100 / 420)
    assert not (tmp_path / "1gpu/sample-3.json").exists()
    assert (tmp_path / "2gpu/sample-3.json").is_file()
    assert json.loads((tmp_path / "state.json").read_text()) == state
