import pytest
from circular_desk.worker import launch, gate


@pytest.mark.gpu
def test_live_pilot():
    launch("pilot")
    proof = gate()
    assert proof["page"]["output_tokens"] > 0
    assert proof["page"]["peak_bytes"] > 0
