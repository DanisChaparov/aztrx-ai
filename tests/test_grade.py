from aztrx.grade import answer_section, check, has_format, numbers


def vals(s):
    return [v for v, _ in numbers(s)]


def test_numbers_school_notation():
    assert vals("2,7·10⁵") == [270000.0]
    assert vals("1,02 \\cdot 10^{6}") == [1020000.0]
    assert vals("\\frac{32}{3}") == [32 / 3]
    assert vals("672 000 Дж") == [672000.0]
    assert vals("x = −2") == [-2.0]
    assert vals("13, 14, 13") == [13.0, 14.0, 13.0]
    assert vals("3,3e-19") == [3.3e-19]


def test_answer_section_takes_last_heading():
    text = "Дано: ... Ответ в общем виде ... **Ответ:** 20 м/с"
    assert answer_section(text).strip(" :*") == "20 м/с"


def test_check_with_units_and_prefixes():
    assert check("Решение... Ответ: 672 кДж", [672000])
    assert check("Ответ: q = 200 мкКл, W = 5 мДж", [0.0002, 0.005])
    assert check("**Ответ:** t = 2 с; v = 20 м/с.", [2, 20])
    assert not check("Ответ: t = 3 с; v = 20 м/с.", [2, 20])


def test_check_alternatives_and_strings():
    assert check("Ответ: ρ = 2700 кг/м³", [2.7], alts=[[2700]])
    assert check("Ответ: FF₁₆", ["FF"])


def test_forbidden_root_only_in_stated_answer():
    assert not check("Ответ: x = 2; x = −3", [2], forbid=[-3])
    assert check("Ответ: x = 2\n\nКорень x = −3 посторонний.", [2], forbid=[-3])


def test_format():
    full = "**Дано:** h = 20 м\n**Найти:** t\n**Решение:** ...\n**Ответ:** 2 с"
    assert has_format(full, "task")
    assert not has_format("Решение: ... Ответ: 2 с", "task")
    assert has_format("Решение: ... Ответ: 2", "example")
    assert has_format("Берілгені: ...\nТабу керек: ...\nШешуі: ...\nЖауабы: 10 см", "task")


def test_unit_powers_are_not_numbers():
    assert vals("a = 2 м/с²") == [2.0]
    assert vals("V = 144 см³") == [144.0]
    assert vals(r"a = 2\ \text{м/с}^2") == [2.0]
    assert not check("Ответ: a = 20 м/с²", [2])


def test_latex_spaces():
    assert vals(r"$1\,600\,000$ см") == [1600000.0]
    assert vals(r"$6{,}4$") == [6.4]
