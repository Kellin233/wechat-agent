import pytest


@pytest.mark.parametrize(("raw", "expected"), [
    ("# 结论\n**重要**和*强调*，~~旧价~~", "【结论】\n重要和强调，（已划去：旧价）"),
    ("1. 保留编号\n  - 二级\n* 第三条\n> 原文", "1. 保留编号\n  • 二级\n• 第三条\n│ 原文"),
    ("|项目|价格|\n|:---|---:|\n|**甲**|¥12|\n|乙|¥20|",
     "• 项目：甲，价格：¥12\n• 项目：乙，价格：¥20"),
    ("[资料](https://example.org/a_(b)?q=a_b#part)", "资料 https://example.org/a_(b)?q=a_b#part"),
    ("说明 `**字面量**`，**看[文档](https://example.org)**", "说明 **字面量**，看文档 https://example.org"),
    ("```python\n# 标题\n    x = a ** 2\nprint('**')\n```", "# 标题\n    x = a ** 2\nprint('**')"),
    ("~~还没写完", "~~还没写完"),
    ("__强调__，foo_bar_baz", "强调，foo_bar_baz"),
    ("上文\n---\n下文", "上文\n────\n下文"),
    ("- [x] 已办\n- [ ] 待办", "☑ 已办\n☐ 待办"),
    ("|名称|表达式|\n|---|---|\n|示例|`a|b`|", "• 名称：示例，表达式：a|b"),
    ("**建议** 12**2**3", "建议 12**2**3"),
    ("例子\n```x = 12 ** 2```\n结束", "例子\nx = 12 ** 2\n结束"),
    ("**版本**v2，__bold__。", "版本v2，bold。"),
    ("```txt\n  - literal\n# comment\n```", "  - literal\n# comment"),
])
def test_native_text(raw, expected):
    from wechat_agent.core.wechat_text import wechat_text
    assert wechat_text(raw) == expected


@pytest.mark.parametrize("text", [
    "普通消息 #话题 #42 @Alice", "a*b*c，3 * 7，2 ** 10", "https://example.org/x_y_z?lang=en_US&k=__a__",
    "if a > b:\n    print(a)", "1. 第一点\n2. 第二点", "__init__(self)", "a | b | c\n普通文本",
    'if __name__ == "__main__":', "x**y**z", "http://x.invalid/a_b?c=2&d=3",
])
def test_literal_text_is_unchanged(text):
    from wechat_agent.core.wechat_text import wechat_text
    assert wechat_text(text) == text
