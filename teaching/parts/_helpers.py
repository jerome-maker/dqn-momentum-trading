# -*- coding: utf-8 -*-
"""Cell constructors shared by every part module.

code(src)            a code cell; the source is dedented so parts can indent it naturally
bi(zh, en)           a bilingual markdown cell (Chinese first); see _bilingual.py
mono(text)           a markdown cell exempt from the bilingual rule (code-block tree, pure formula)
unit(...)            the bilingual header every unit opens with
"""
import textwrap

import nbformat as nbf

from parts._bilingual import bi, mono  # noqa: F401  (re-exported)


def code(src):
    return nbf.v4.new_code_cell(textwrap.dedent(src).strip("\n"))


def unit(num, node, zh, en, source, refs, needs_zh, needs_en):
    """Unit header: number, node id, both names, the source files it mirrors, the literature, the prerequisites."""
    return bi(
        f"# 單元 {num}　[{node}] {zh}\n\n"
        f"- 對應程式：{source}\n- 文獻：{refs}\n- 先備節點：{needs_zh}",
        f"# Unit {num} [{node}] {en}\n\n"
        f"- Source: {source}\n- References: {refs}\n- Prerequisites: {needs_en}",
    )
