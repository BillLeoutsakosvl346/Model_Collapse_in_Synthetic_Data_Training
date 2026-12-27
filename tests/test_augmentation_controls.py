"""Local checks for the two equal-update controls, without GPU or private data."""
import numpy as np
import pytest

from model_collapse.common import config, digest
from model_collapse.cloud import augmentation as cloud, augmentation_budget as budget
from model_collapse.science import augmentation_targets as answers
from model_collapse.workflow import augmentation as aug, completion
from model_collapse.workflow.selection import training_contract


def condition(name, kind="full"):
    return config(aug.DEFINITION.parent/name/(kind+".yaml"))


def test_frozen_offsets_are_recovered_in_bank_order():
    rows = {("shard", i): {"id": str(i), "text": str(i)} for i in [3, 5]}
    def request(i, offset):
        return ["shard", i, offset, digest(sorted(answers.document_keys(rows["shard", i])))]
    windows = {"a": [request(5, 128), request(3, 0), request(5, 0)]}
    prompts = {"a": np.array([np.arange(64) + x for x in (628,300,500)], dtype=np.int32)}
    def run():
        return answers.recover(rows.items(), windows, prompts,
                               lambda t: list(range(int(t)*100, int(t)*100+256)))["a"]
    assert np.array_equal(run(), prompts["a"] + 64)
    prompts["a"][1, 0] += 1
    with pytest.raises(ValueError, match="source, prompt"):
        run()
    prompts["a"][1, 0] -= 1
    rows["shard", 5]["id"] = "different"
    with pytest.raises(ValueError, match="source, prompt"):
        run()
    del rows["shard", 5]
    with pytest.raises(ValueError, match="Incomplete"):
        run()


def test_matching_and_acceptance_isolation():
    signatures, contracts = set(), set()
    baseline = condition(aug.DEFINITION.name)
    for name in aug.TAGS:
        c = condition(name)
        expected = {"experiment_id", "completion_arms", "extra_target_source", "answer_manifest",
                    "generation_decoder", "do_sample", "temperature", "top_p", "top_k", "sampling_policy",
                    "candidate_selection"}
        assert {k for k in c.keys() | baseline.keys() if c.get(k) != baseline.get(k)} <= expected
        assert aug.update_count(c) == 157 and c["generations"] == 10
        arm = completion.arm_config(c, aug.specs(c)[0]["id"])
        aug.validate(arm)
        assert aug.decoding_settings(aug.probe_config(arm)) == aug.decoding_settings(baseline)
        assert (aug.ANSWERS in cloud.bank_folders(c)) == (name == aug.REAL)
        signatures.add(cloud.signature("fixed-runtime",aug.DEFINITION.parent/name))
        contracts.add(training_contract(arm))
    assert len(signatures) == len(contracts) == len(aug.TAGS) == 4
    for name, patch in [(aug.REAL, {"answer_manifest":"x"}), (aug.REAL, {"extra_target_source":"sampling"}),
                        (aug.SAMPLED, {"answer_manifest":aug.ANSWER_HASH}), (aug.SAMPLED, {"top_k":50}),
                        (aug.SAMPLED, {"do_sample":False}), (aug.SAMPLED, {"sampling_policy":"new"}),
                        (aug.SAMPLED, {"generation_purpose":"probe"})]:
        with pytest.raises(ValueError):
            aug.validate({**condition(name),**patch})


def test_real_rows_have_no_synthetic_component():
    p, t, labels = aug.combine(*(np.full((10000,64), i, dtype=np.int32) for i in range(1,5)), extra_real=True)
    ids, attn, mask = aug.assemble(p,t,0)
    assert not labels.any() and len(labels) == 20000
    assert np.all(ids[:10000,65:]==2) and np.all(ids[10000:,65:]==4)
    assert attn.all() and mask.sum()==1280000 and not mask[:,:65].any()


def test_real_and_sampled_use_separate_authorizations():
    ledger = dict(total_budget_usd=130, setup_budget_usd=6.1, launches=[], volumes={}, allocations={})
    for name in (aug.REAL, aug.SAMPLED):
        with pytest.raises(RuntimeError, match="authorization"):
            budget.admit(ledger,10,"smoke",name=name)
    limit = dict(authorization="test", budget_usd=5, reserve_usd=2, validation_cap_usd=.15,
                 validation_max_seconds=600)
    ledger["allocations"][aug.REAL] = limit
    assert budget.admit(ledger,10,"smoke",name=aug.REAL)==600
    with pytest.raises(RuntimeError, match="authorization"):
        budget.admit(ledger,10,"smoke",name=aug.SAMPLED)
    with pytest.raises(RuntimeError, match="forecast"):
        budget.admit(ledger,10,"full",20000,name=aug.REAL)
    rid="20261221T010000Z-full-augreal-123456"
    resources=dict(run_id=rid, allocation=aug.REAL, storage_backend="container_only", volume_id=None)
    cloud.check_allocation(rid,resources)
    with pytest.raises(RuntimeError):
        cloud.check_allocation(rid,dict(resources,allocation=aug.SAMPLED))


def test_true_multinomial_decoding_is_reproducible_and_rng_isolated(tmp_path,monkeypatch):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from model_collapse import engine
    monkeypatch.setattr(engine, "device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    engine.seed_all(42)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=29, hidden_size=16, intermediate_size=32,
        num_attention_heads=2,num_hidden_layers=1,max_position_embeddings=256,
        bos_token_id=0,eos_token_id=2,pad_token_id=2)).eval()
    prompts=np.tile(np.arange(64,dtype=np.int32)%25+3,(4,1))
    c=condition(aug.SAMPLED,"smoke")
    weights=engine.weights_hash(model)
    rng=torch.get_rng_state()
    def generate(directory,cycle):
        return engine.generate(tmp_path/directory,cycle,model,completion._visible_prompt(prompts,0),c,weights)
    x,g=generate("one",0)
    y,_=generate("two",0)
    z,_=generate("three",1)
    assert np.array_equal(x,y) and not np.array_equal(x,z) and x.shape==(4,64)
    assert torch.equal(rng,torch.get_rng_state()) and not np.array_equal(x[0],x[1])
    aug.audit_generation(g,weights,4,c,0,"training")
    with pytest.raises(RuntimeError):
        aug.audit_generation(g,weights,4,aug.probe_config(c),0,"probe")
    with pytest.raises(RuntimeError):
        aug.audit_generation(g,"wrong",4,c,0,"training")
