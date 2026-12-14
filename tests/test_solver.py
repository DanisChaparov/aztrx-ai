import io

from PIL import Image

from aztrx.solver import answer_key, pick_majority, prepare_image


def test_answer_key_ignores_wording():
    a = "Решение...\n**Ответ:** $t = 2$ с, $v = 20$ м/с"
    b = "**Ответ:** скорость 20 м/с, время 2 с."
    assert answer_key(a) == answer_key(b)


def test_majority_picks_agreeing_draft():
    drafts = ["**Ответ:** 3", "**Ответ:** 5", "Другое оформление.\n**Ответ:** x = 5"]
    s = pick_majority(drafts)
    assert s.text == drafts[1] and abs(s.agreement - 2 / 3) < 1e-9


def test_majority_without_agreement_keeps_first():
    s = pick_majority(["**Ответ:** 1", "**Ответ:** 2", "**Ответ:** 3"])
    assert s.text == "**Ответ:** 1"


def test_prepare_image_downscales_and_converts():
    b = io.BytesIO()
    Image.new("RGBA", (4000, 1000), (255, 255, 255, 255)).save(b, "PNG")
    out = Image.open(io.BytesIO(prepare_image(b.getvalue())))
    assert out.format == "JPEG" and max(out.size) == 1600
