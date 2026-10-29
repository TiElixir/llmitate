import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from build_dataset import make_windows
from parse_export import classify
from transcript import (
    build_prompt,
    build_segments,
    messages_to_lines,
    parse_reply,
    tokenize_segments,
)
from utils import extract_emojis, fix_value

CFG = {
    "target_alias": "Divyanshi",
    "my_alias": "Yash",
    "timezone": "Asia/Kolkata",
    "session_gap_minutes": 60,
    "context_chars": 5500,
    "window_chars": 400,
}
T0 = 1_768_000_000_000


def msg(role, text, minutes=0):
    return {"role": role, "text": text, "ts": T0 + minutes * 60_000}


class CharTok:
    bos_token_id = None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_classify_drops_system_messages():
    assert classify({"content": "Liked a message"})[0] == "like"
    assert classify({"content": "Liked a reel"})[0] == "like"
    assert classify({"content": "Reacted 😂 to your message "})[0] == "reaction"
    assert classify({"content": "Divyanshi sent an attachment."})[0] == "attachment_notice"
    assert classify({"content": "You unsent a message"})[0] == "unsent"


def test_classify_media_and_text():
    share = {"content": "You sent an attachment.", "share": {"link": "https://www.instagram.com/reel/abc/"}}
    assert classify(share) == ("media", "[reel]")
    assert classify({"photos": [{}]}) == ("media", "[photo]")
    assert classify({"content": "Yess 🤣🤣 (edited)"}) == ("text", "Yess 🤣🤣")


def test_emojis_survive_mojibake_and_graphemes():
    raw = "ok ð\u009f¤£"
    assert fix_value(raw) == "ok 🤣"
    assert extract_emojis("hi🙂‍↕️ 🫶🏻") == ["🙂‍↕️", "🫶🏻"]


def test_sessions_get_headers():
    lines = messages_to_lines([msg("me", "a"), msg("them", "b", 5), msg("me", "c", 200)], 60)
    assert [l["kind"] for l in lines] == ["header", "me", "them", "header", "me"]


def test_prompt_ends_with_target_label_and_starts_with_header():
    p = build_prompt([msg("me", "kya kar rhi"), msg("them", "Kuch nhi"), msg("me", "ok")], CFG)
    assert p.startswith("--- ") and p.endswith("\nDivyanshi:")
    assert "Yash: kya kar rhi\nDivyanshi: Kuch nhi\nYash: ok\n" in p


def test_parse_reply_splits_bursts_and_stops_at_other_speaker():
    raw = " Abhi toh bola 8?\nDivyanshi: Phir se kuch sunnan h?🤧\nsecond line\nDivyanshi: [reel]\nYash: hmm"
    assert parse_reply(raw, CFG) == ["Abhi toh bola 8?", "Phir se kuch sunnan h?🤧\nsecond line"]
    assert parse_reply(" a\nDivyanshi: b\nDivyanshi: c", CFG, max_burst=2) == ["a", "b"]


def test_loss_mask_covers_only_target_text_and_burst_labels():
    lines = messages_to_lines(
        [msg("me", "hi"), msg("them", "a"), msg("them", "[reel]"), msg("them", "b"), msg("me", "x")], 60
    )
    segs = build_segments(lines, 0, len(lines), 0, CFG)
    enc = tokenize_segments(CharTok(), segs, 10_000)
    trained = "".join(chr(t) for t in enc["labels"] if t != -100)
    assert trained == " a\n" + "Divyanshi:" + "Divyanshi:" + " b\n" + "Yash:"
    assert len(enc["labels"]) == len(enc["input_ids"])


def test_context_only_lines_before_train_from():
    lines = messages_to_lines([msg("me", "hi"), msg("them", "a"), msg("them", "b")], 60)
    segs = build_segments(lines, 0, len(lines), 3, CFG)  # only line 3 ("b") trainable
    trained = "".join(s for s, f in segs if f)
    assert trained == "Divyanshi:" + " b\n"


def test_windows_train_every_line_exactly_once():
    messages = [msg("me" if i % 2 else "them", f"message number {i}", i) for i in range(120)]
    lines = messages_to_lines(messages, 60)
    wins = make_windows(lines, 0, len(lines), CFG)
    assert len(wins) > 3
    cursor = 0
    for s, e, train_from in wins:
        assert train_from == cursor and s <= train_from < e
        cursor = e
    assert cursor == len(lines)
