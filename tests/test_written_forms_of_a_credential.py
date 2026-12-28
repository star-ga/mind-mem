# Copyright 2026 STARGA, Inc.
"""A credential is found in each form in which programs write a line end, a separator and a quote in front of it."""

from __future__ import annotations

import time

import pytest

from mind_mem.secret_text import filtered

VALUE = "a1B2" + "c3D4e5F6g7H8j9K0mNpQ"
#: Shapes that are known by their own beginning, made here in parts.
KEYS = [
    "sk-" + "a1B2c3D4e5F6g7H8j9K0mNpQ",
    "github_" + "pat_" + "a1B2c3D4e5" * 4,
    "npm_" + "a1B2c3D4e5" * 4,
    "hf_" + "a1B2c3D4e5" * 4,
    "eyJ" + "a1B2c3D4e5F6" + "." + "a1B2c3D4e5F6" + "." + "a1B2c3D4e5F6",
]
#: What stands in front: a plain character, or one that a program wrote as letters and digits.
BEFORE = {
    "nothing": "",
    "line end": "\n",
    "JSON line end": r"\n",
    "JSON in JSON": r"\\n",
    "Windows line end": r"\r\n",
    "JSON tab": r"\t",
    "JSON form feed": r"\f",
    "JSON code": r"\u000a",
    "JSON code of a quote": r"\u0022",
    "byte": r"\x0a",
    "octal": r"\012",
    "web address": "%0A",
    "web address, space": "%20",
    "web address, question": "?",
    "web address, question twice": "%253F",
    "web address, next field": "&",
    "web page": "&#10;",
    "web page, tag": "<br>",
    "colour of a terminal": "\x1b[32m",
    "colour, two numbers": "\x1b[1;32m",
    "colour of many": "\x1b[38;5;208m",
    "end of a terminal line": "\x1b[K",
    "end of a colour, written": r"\u001b[0m",
    "short end of a colour": "\x1b[m",
    "log": "2026-12-27T10:00:00Z INFO ",
    "quoted mail": "> ",
    "list": "- ",
    "name in front": "MY_",
}
BETWEEN = {
    "equals": "=",
    "colon": ": ",
    "arrow": " => ",
    "assignment": " := ",
    "JSON": '": "',
    "JSON in text": r"\": \"",
    "JSON in JSON": r"\\\": \\\"",
    "Python": "': '",
    "web address": "%3D",
    "web address, colon": "%22%3A%22",
    "web address, twice": "%2522%253A%2522",
    "web page": "&quot;: &quot;",
    "web page, numbers": "&#34;:&#34;",
    "JSON codes": r"\u0022:\u0022",
    "JSON code of equals": r"\u003d",
    "line between": ":\n  ",
    "written line between": r":\n  ",
}


@pytest.mark.parametrize("key", KEYS, ids=lambda key: key[:4])
@pytest.mark.parametrize("before", BEFORE.values(), ids=BEFORE.keys())
def test_a_key_is_found_behind_each_form(before: str, key: str) -> None:
    if before == "MY_":
        pytest.skip("a key with a name in front of it is a longer word")
    shown, count = filtered(f"see {before}{key} here")
    assert count == 1 and key not in shown and shown.startswith("see ") and shown.endswith(" here")


@pytest.mark.parametrize("between", BETWEEN.values(), ids=BETWEEN.keys())
@pytest.mark.parametrize("name", ["token", "api_key", "SECRET", "password", "access-key", "accessToken", "authToken"])
@pytest.mark.parametrize("before", BEFORE.values(), ids=BEFORE.keys())
def test_a_value_is_found_behind_its_name_in_each_form(before: str, name: str, between: str) -> None:
    shown, count = filtered(f"see {before}{name}{between}{VALUE} here")
    assert count == 1 and VALUE not in shown and name in shown and shown.endswith(" here")


@pytest.mark.parametrize("space", [" ", "%20", "%2520", "%09", "+", r"\u0020", "&nbsp;", r"\n"])
@pytest.mark.parametrize("before", BEFORE.values(), ids=BEFORE.keys())
def test_a_bearer_value_is_found_in_each_form(before: str, space: str) -> None:
    if before == "MY_":
        pytest.skip("this is a name, not the word")
    shown, count = filtered(f"see {before}Bearer{space}{VALUE} here")
    assert count == 1 and VALUE not in shown


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        (rf"https:\/\/user:{VALUE}@example.org", "@example.org"),
        (f"<password>{VALUE}</password><user>me</user>", "</password><user>me</user>"),
        (f"&lt;password&gt;{VALUE}&lt;/password&gt;", "&lt;/password&gt;"),
        (f"tool --password {VALUE} --verbose", " --verbose"),
        (f"https://example.org/?password%3D{VALUE}&page=2", "&page=2"),
        (f"password%253A%2522{VALUE}%2522%252C", "%2522%252C"),
        (f"token%3D{VALUE}+and+more", "+and+more"),
    ],
)
def test_a_value_is_found_and_what_stands_behind_it_stays(text: str, kept: str) -> None:
    shown, count = filtered(text)
    assert count == 1 and VALUE not in shown and shown.endswith("[REDACTED]" + kept)


@pytest.mark.parametrize(
    "text",
    [
        "https://example.org/issues?q=is%3Aopen+label%3Apassword%3A+how+to+reset&page=2&sort=updated",
        "https://example.org/?q=password%3Dreset%2Fnow%2Fplease&page=1",
        "https://example.org/?q=token%3A+how+to+rotate+tokens+2026&page=1",
        "use --password-file, or --token given-by-you; the --password option is long",
        "the token is here, and the password is not",
        r"C:\new\tokens\readme and \nthe bearer of good news",
        "task-1234567890abcdefghijklmnop and disk-usage-of-the-first-partition",
        "tokens: 12000, secrets: none, password: ask your administrator",
        "https://example.org/?page=2&token=&lang=en%20us",
        "\x1b[32mpassed\x1b[0m 120 tests, api_key: missing",
        r"{\"max_tokens\": 4096, \"password\": null}",
        "see docs/api_key.md: /home/user/projects/mind/docs/reference2/index.md",
    ],
)
def test_a_text_with_no_credential_stays_as_it_is(text: str) -> None:
    assert filtered(text) == (text, 0)


@pytest.mark.parametrize("part", [r"\n", r"token\"", "token&quot;", "%0A%22token", "\x1b[1;32mtoken: ", r"bearer\n", "password%20%20"])
def test_the_time_grows_with_the_text_only(part: str) -> None:
    text = part * (400_000 // len(part))
    begin = time.perf_counter()
    filtered(text)
    assert time.perf_counter() - begin < 5
