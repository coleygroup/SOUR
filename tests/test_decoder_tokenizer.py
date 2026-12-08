import pytest

from sour.chemistry import canonical_smiles, safe_to_smiles, smiles_to_safe
from sour.decoder.correction import CorrectionPrompt
from sour.decoder.tokenizer import MARKERS, PrefixBuilder, bit_token, feedback_tokens, load_tokenizer
from sour.decoder.feedback import Feedback

SMILES = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"]


@pytest.fixture(scope="module")
def tokenizers():
    return load_tokenizer("datamol-io/safe-gpt"), load_tokenizer("datamol-io/safe-gpt", feedback=True)


def test_vocabulary_sizes(tokenizers):
    base, correction = tokenizers
    assert len(base) == 5979
    assert len(correction) == 5979 + 308 == 6287
    assert len(feedback_tokens()) == 308
    assert correction.convert_tokens_to_ids(feedback_tokens()) == list(range(5979, 6287))


@pytest.mark.parametrize("smiles", SMILES)
def test_safe_round_trip(tokenizers, smiles):
    base, _ = tokenizers
    safe = smiles_to_safe(smiles)
    assert safe_to_smiles(safe) == canonical_smiles(smiles)
    ids = base.encode(safe, add_special_tokens=False)
    assert base.decode(ids, skip_special_tokens=True).replace(" ", "") == safe


def test_prefix_layout(tokenizers):
    base, _ = tokenizers
    builder = PrefixBuilder(base)
    prefix = builder.prefix("C9H8O4", [17, 3, 17, 4095])
    formula_id, fingerprint_id, safe_id = base.convert_tokens_to_ids(list(MARKERS))
    assert prefix[0] == base.bos_token_id and prefix[1] == formula_id and prefix[-1] == safe_id
    fp = prefix.index(fingerprint_id)
    assert prefix[2:fp] == base.encode("C9H8O4", add_special_tokens=False)
    assert prefix[fp + 1:-1] == base.convert_tokens_to_ids([bit_token(b) for b in (3, 17, 4095)])


def test_correction_example_masks_prompt(tokenizers):
    _, correction = tokenizers
    prompt = CorrectionPrompt(correction)
    feedback = Feedback(edits=[(2, -8)], keeps=[(0, 3)], missing=[("C6H5", 7)], confidence=4)
    record = {"formula": "C9H8O4", "bits": [1, 2], "current_safe": "CC(=O)O", "target_safe": "CCO",
              "round": 0, "feedback": feedback.to_dict()}
    ids, labels = prompt.example(record)
    target = labels[labels.index(next(l for l in labels if l != -100)):]
    assert target == [*correction.encode("CCO", add_special_tokens=False), correction.eos_token_id]
    tokens = correction.convert_ids_to_tokens(ids[: len(ids) - len(target)])
    assert tokens[-1] == "[NEXT]"
    assert tokens[tokens.index("[EDIT]") + 1:tokens.index("[KEEP]")] == ["<safe_pos_002>", "<score_m08>"]
    assert tokens[tokens.index("[CONFIDENCE]") + 1] == "<confidence_04>"
    control = Feedback.from_dict(record["feedback"]).control()
    assert control.edits == [(0, -3)] and control.keeps == [(2, 8)]
    assert control.missing == [("C6H5", 0)] and control.confidence == 3
