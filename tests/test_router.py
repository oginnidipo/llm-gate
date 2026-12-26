import pytest

from llm_gate.config import parse_config
from llm_gate.router import InvalidHeader, Router, UnknownModel, extract_context


def test_extract_context_defaults() -> None:
    ctx = extract_context({})
    assert ctx.tenant_id is None
    assert len(ctx.request_id) == 32
    assert extract_context({}).request_id != ctx.request_id


def test_extract_context_reads_headers() -> None:
    ctx = extract_context({"x-tenant-id": "team.a:1", "x-request-id": "abc-1"})
    assert (ctx.tenant_id, ctx.request_id) == ("team.a:1", "abc-1")


def test_extract_context_rejects_bad_tenant() -> None:
    with pytest.raises(InvalidHeader) as exc:
        extract_context({"x-tenant-id": "x" * 200})
    assert exc.value.header == "x-tenant-id"


def test_candidates_unknown_model() -> None:
    import httpx

    cfg = parse_config(
        {
            "providers": {"p": {"base_url": "http://x/v1"}},
            "routes": [{"model": "a", "provider": "p", "upstream_model": "b"}],
        }
    )
    router = Router(cfg, httpx.AsyncClient(), {})
    route = router.candidates("a")[0]
    assert route.upstream_model == "b"
    with pytest.raises(UnknownModel):
        router.candidates("b")
    assert "authorization" not in router.upstream_headers(route, extract_context({}))
