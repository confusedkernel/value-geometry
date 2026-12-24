"""Tests for zh_check: Taiwan-standard characters pass, Simplified text fails."""

import pytest

from crossling.zh_check import check_text


@pytest.mark.parametrize("text", ["石灰岩", "傢伙", "佣金", "吉凶", "周杰倫", "岳父", "污染", "雇用", "公里", "皇后"])
def test_taiwan_standard_text_has_no_error(text):
    assert check_text(text)[0] is None


@pytest.mark.parametrize("text", ["减法", "这个", "软件", "环境污染严重", "雇佣关系", "对于", "并且", "身体"])
def test_simplified_text_is_an_error(text):
    assert check_text(text)[0] is not None
