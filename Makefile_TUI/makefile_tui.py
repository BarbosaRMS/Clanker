#!/usr/bin/env python3
"""
makefile_tui - a Textual TUI to create and edit Makefiles (C / C++ oriented).

Usage:
    pip install textual
    python makefile_tui.py [path/to/Makefile]

If a Makefile (GNUmakefile / makefile / Makefile) exists in the current directory
it is parsed and used to populate the UI. Otherwise you are offered a C or C++
template.

Layout
    Left   : Targets (rules, pattern rules, includes, conditionals, raw blocks)
    Middle : Variables (CC, CFLAGS, SRCS ...)
    Right  : Editor for the selected target  |  live Preview of the Makefile

Keys (see footer):
    Ctrl+S save      Ctrl+Q quit       Ctrl+R run selected target with make
    Ctrl+O compiler-options picker     Ctrl+T template     Ctrl+Z undo (structural)
    F2 new  F3 delete  F4/F5 move up/down  (act on the pane that has focus)
    F8 toggle Editor/Preview
    Autocomplete: starts as you type; Up/Down choose, Tab accepts, Esc closes,
    Ctrl+Space forces the list.

Round-trip notes: the file is parsed into variables / rules / includes and
regenerated on save. Comments directly above an item stay attached to it,
conditional (ifeq..endif) and define..endef blocks are kept verbatim as editable
raw blocks, and line continuations are re-wrapped. A Makefile.bak is written the
first time an existing file is overwritten.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import itertools
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    ContentSwitcher,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    OptionList,
    RichLog,
    Select,
    SelectionList,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

# ════════════════════════════════════════════════════════════════════════════
#  Model
# ════════════════════════════════════════════════════════════════════════════

_uid = itertools.count(1)
ASSIGN_OPS = ["=", ":=", "::=", "?=", "+=", "!="]


@dataclass
class Item:
    comment: list = field(default_factory=list)  # raw comment lines above the item
    uid: int = field(default_factory=lambda: next(_uid))


@dataclass
class Var(Item):
    name: str = ""
    op: str = ":="
    value: str = ""
    prefix: str = ""  # export / override / private
    inline: str = ""  # trailing "# comment"


@dataclass
class Rule(Item):
    targets: str = ""
    prereqs: str = ""  # may include "| order-only"
    recipe: list = field(default_factory=list)
    colons: str = ":"
    inline: str = ""

    @property
    def names(self) -> list:
        return self.targets.split()

    @property
    def is_pattern(self) -> bool:
        return "%" in self.targets


@dataclass
class Raw(Item):
    text: str = ""
    kind: str = "other"  # include | cond | define | comment | other


@dataclass
class PhonyMarker(Item):
    """Position at which the combined .PHONY line is emitted."""


VAR_RE = re.compile(
    r"^(?P<prefix>(?:(?:export|override|private|unexport)\s+)*)"
    r"(?P<name>[^\s:#=+?!]+)\s*"
    r"(?P<op>:::=|::=|:=|\+=|\?=|!=|=)\s*(?P<value>.*)$",
    re.S,
)
RULE_RE = re.compile(r"^(?P<targets>[^\s:=#][^:=#]*?)\s*(?P<colons>::?)(?!=)\s*(?P<rest>.*)$", re.S)
COND_RE = re.compile(r"^\s*(ifeq|ifneq|ifdef|ifndef)\b")
ENDIF_RE = re.compile(r"^\s*endif\b")
DEFINE_RE = re.compile(r"^\s*(override\s+)?define\b")
ENDEF_RE = re.compile(r"^\s*endef\b")
INCLUDE_RE = re.compile(r"^\s*(-include|sinclude|include)\b")
OTHER_DIRECTIVE_RE = re.compile(r"^\s*(export|unexport|vpath|undefine)\b")


def _has_cont(s: str) -> bool:
    return (len(s) - len(s.rstrip("\\"))) % 2 == 1


def _read_logical(lines, i):
    """Join backslash-continued lines. Returns (joined, next_index, physical_lines)."""
    phys = [lines[i]]
    joined = lines[i]
    while _has_cont(phys[-1]) and i + 1 < len(lines):
        i += 1
        phys.append(lines[i])
        joined = joined[:-1].rstrip() + " " + lines[i].strip()
    return joined, i + 1, phys


def _scan_depth(s: str):
    """Yield (index, char, depth_before) tracking $( ) / ${ } nesting."""
    depth = 0
    for i, c in enumerate(s):
        yield i, c, depth
        if c in "({" and (depth > 0 or (i > 0 and s[i - 1] == "$")):
            depth += 1
        elif c in ")}" and depth > 0:
            depth -= 1


def split_comment(s: str):
    """Split trailing '# comment' (outside $() and not escaped)."""
    skip = False
    for i, c, depth in _scan_depth(s):
        if skip:
            skip = False
            continue
        if c == "\\":
            skip = True
        elif c == "#" and depth == 0:
            return s[:i].rstrip(), s[i:]
    return s.rstrip(), ""


def split_words(s: str) -> list:
    """Whitespace split that respects $(...) nesting and quotes."""
    out, cur, quote = [], [], ""
    for _i, c, depth in _scan_depth(s):
        if quote:
            cur.append(c)
            if c == quote:
                quote = ""
        elif c in "\"'":
            quote = c
            cur.append(c)
        elif c.isspace() and depth == 0:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(c)
    if cur:
        out.append("".join(cur))
    return out


def wrap_value(head: str, value: str, width: int = 78) -> list:
    """Return lines for 'head value', wrapping with ' \\' continuation when long."""
    words = split_words(value)
    if not words:
        return [head.rstrip()]
    if len(head) + 1 + len(value) <= width:
        return [f"{head} {value}"]
    lines, cur = [], head
    first = True
    for w in words:
        if not first and len(cur) + 1 + len(w) > width:
            lines.append(cur + " \\")
            cur = "    " + w
        else:
            cur = f"{cur} {w}"
        first = False
    lines.append(cur)
    return lines


class Makefile:
    def __init__(self) -> None:
        self.items: list = []
        self.phony: list = []

    # -- queries ------------------------------------------------------------
    def vars(self) -> list:
        return [i for i in self.items if isinstance(i, Var)]

    def listed(self) -> list:
        return [i for i in self.items if isinstance(i, (Rule, Raw))]

    def get_var(self, name: str):
        for v in self.vars():
            if v.name == name:
                return v
        return None

    def var_names(self) -> list:
        names = [v.name for v in self.vars()]
        for it in self.items:  # variables assigned inside conditionals / defines
            if isinstance(it, Raw):
                for m in re.finditer(r"^\s*(?:export\s+)?([A-Za-z_][\w.]*)\s*(?:::?=|\+=|\?=|=)", it.text, re.M):
                    names.append(m.group(1))
        seen, out = set(), []
        for n in names:
            if n and n not in seen:
                seen.add(n)
                out.append(n)
        return out

    def target_names(self) -> list:
        out = []
        for it in self.items:
            if isinstance(it, Rule):
                for n in it.names:
                    if "%" not in n and not n.startswith(".") and "$" not in n and n not in out:
                        out.append(n)
        return out

    def find(self, uid: int):
        for it in self.items:
            if it.uid == uid:
                return it
        return None

    def is_phony(self, rule: Rule) -> bool:
        return bool(rule.names) and all(n in self.phony for n in rule.names)

    def set_phony(self, rule: Rule, on: bool) -> None:
        for n in rule.names:
            if on and n not in self.phony:
                self.phony.append(n)
            if not on and n in self.phony:
                self.phony.remove(n)
        if on and not any(isinstance(i, PhonyMarker) for i in self.items):
            pos = next((k for k, i in enumerate(self.items) if isinstance(i, Rule)), len(self.items))
            self.items.insert(pos, PhonyMarker())

    # -- snapshots (undo) ---------------------------------------------------
    def snapshot(self):
        return copy.deepcopy(self.items), list(self.phony)

    def restore(self, snap) -> None:
        self.items, self.phony = copy.deepcopy(snap[0]), list(snap[1])

    # -- generation ---------------------------------------------------------
    def generate(self) -> str:
        out: list = []
        prev = None
        i = 0
        items = self.items
        while i < len(items):
            it = items[i]
            kind = type(it).__name__
            if isinstance(it, PhonyMarker) and not self.phony:
                i += 1
                continue
            if prev is not None and not (prev == "Var" and kind == "Var" and not it.comment):
                out.append("")
            out.extend(it.comment)
            if isinstance(it, Var):
                run = []
                j = i
                while j < len(items) and isinstance(items[j], Var):
                    run.append(items[j])
                    j += 1
                pad = min(max(len(v.prefix) + len(v.name) for v in run), 14)
                # render the whole run of vars (comments handled per var)
                for k, v in enumerate(run):
                    if k:
                        out.extend(v.comment)
                    out.extend(self._render_var(v, pad))
                prev = "Var"
                i = j
                continue
            if isinstance(it, Rule):
                head = f"{it.targets.strip()}{it.colons}"
                lines = wrap_value(head, it.prereqs.strip())
                if it.inline:
                    lines[-1] += "  " + it.inline
                out.extend(lines)
                out.extend("\t" + r for r in it.recipe if r.strip())
            elif isinstance(it, Raw):
                out.extend(it.text.split("\n"))
            elif isinstance(it, PhonyMarker):
                out.extend(wrap_value(".PHONY:", " ".join(self.phony)))
            prev = kind
            i += 1
        return "\n".join(out).rstrip("\n") + "\n" if out else ""

    @staticmethod
    def _render_var(v: Var, pad: int) -> list:
        left = (v.prefix + v.name).ljust(pad)
        lines = wrap_value(f"{left} {v.op}", v.value.strip())
        if v.inline:
            lines[-1] += "  " + v.inline
        return lines

    # -- parsing ------------------------------------------------------------
    @classmethod
    def parse(cls, text: str) -> "Makefile":
        mk = cls()
        lines = text.replace("\r\n", "\n").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        n, i = len(lines), 0
        pending: list = []
        last_rule = None

        def flush_pending():
            nonlocal pending
            if pending:
                mk.items.append(Raw(text="\n".join(pending), kind="comment"))
                pending = []

        def take_pending():
            nonlocal pending
            c, pending = pending, []
            return c

        while i < n:
            line = lines[i]
            stripped = line.strip()

            if line.startswith("\t") and last_rule is not None:
                cmd = line[1:]
                last_rule.recipe.append(cmd)
                while _has_cont(cmd) and i + 1 < n:
                    i += 1
                    cmd = lines[i][1:] if lines[i].startswith("\t") else lines[i]
                    last_rule.recipe.append(cmd)
                i += 1
                continue

            if not stripped:
                j = i
                while j < n and not lines[j].strip():
                    j += 1
                if last_rule is not None and j < n and lines[j].startswith("\t"):
                    i = j
                    continue
                flush_pending()
                last_rule = None
                i = j
                continue

            if stripped.startswith("#"):
                pending.append(line)
                i += 1
                continue

            last_rule = None

            if line.startswith("\t"):
                flush_pending()
                mk.items.append(Raw(text=line, kind="other"))
                i += 1
                continue

            if COND_RE.match(line):
                depth, block = 0, []
                while i < n:
                    block.append(lines[i])
                    if COND_RE.match(lines[i]):
                        depth += 1
                    elif ENDIF_RE.match(lines[i]):
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                    i += 1
                mk.items.append(Raw(text="\n".join(block), kind="cond", comment=take_pending()))
                continue

            if DEFINE_RE.match(line):
                block = []
                while i < n:
                    block.append(lines[i])
                    i += 1
                    if ENDEF_RE.match(block[-1]):
                        break
                mk.items.append(Raw(text="\n".join(block), kind="define", comment=take_pending()))
                continue

            if INCLUDE_RE.match(line):
                _, i, phys = _read_logical(lines, i)
                mk.items.append(Raw(text="\n".join(phys), kind="include", comment=take_pending()))
                continue

            logical, nxt, phys = _read_logical(lines, i)

            m = VAR_RE.match(logical)
            if m:
                value, inline = split_comment(m.group("value"))
                mk.items.append(
                    Var(
                        name=m.group("name"),
                        op=m.group("op"),
                        value=value.strip(),
                        prefix=m.group("prefix"),
                        inline=inline,
                        comment=take_pending(),
                    )
                )
                i = nxt
                continue

            if OTHER_DIRECTIVE_RE.match(logical):
                mk.items.append(Raw(text="\n".join(phys), kind="other", comment=take_pending()))
                i = nxt
                continue

            m = RULE_RE.match(logical)
            if m:
                rest, inline = split_comment(m.group("rest"))
                prereqs, inline_cmd = rest, None
                for k, c, depth in _scan_depth(rest):
                    if c == ";" and depth == 0:
                        prereqs, inline_cmd = rest[:k], rest[k + 1 :].strip()
                        break
                rule = Rule(
                    targets=m.group("targets").strip(),
                    prereqs=prereqs.strip(),
                    colons=m.group("colons"),
                    inline=inline,
                    comment=take_pending(),
                )
                if inline_cmd:
                    rule.recipe.append(inline_cmd)
                i = nxt
                if rule.targets == ".PHONY":
                    for name in rule.prereqs.split():
                        if name not in mk.phony:
                            mk.phony.append(name)
                    if not any(isinstance(x, PhonyMarker) for x in mk.items):
                        mk.items.append(PhonyMarker(comment=rule.comment))
                    last_rule = None
                    continue
                mk.items.append(rule)
                last_rule = rule
                continue

            mk.items.append(Raw(text="\n".join(phys), kind="other", comment=take_pending()))
            i = nxt

        flush_pending()
        return mk


# ════════════════════════════════════════════════════════════════════════════
#  Knowledge base (completion + compiler options)
# ════════════════════════════════════════════════════════════════════════════

COMMON_VARS = {
    "CC": "C compiler", "CXX": "C++ compiler", "CFLAGS": "C compiler flags",
    "CXXFLAGS": "C++ compiler flags", "CPPFLAGS": "preprocessor flags (-I -D -MMD)",
    "LDFLAGS": "linker flags (-L ...)", "LDLIBS": "libraries to link (-l...)",
    "LIBS": "libraries", "LD": "linker", "AR": "archiver", "ARFLAGS": "archiver flags",
    "AS": "assembler", "ASFLAGS": "assembler flags", "RM": "remove command",
    "TARGET": "output binary", "BIN": "binary name", "NAME": "project name",
    "SRCS": "source files", "SRC": "source files", "OBJS": "object files",
    "OBJ": "object files", "DEPS": "dependency (.d) files", "HDRS": "header files",
    "SRC_DIR": "source directory", "INC_DIR": "include directory",
    "BUILD_DIR": "build directory", "OBJ_DIR": "object directory",
    "BIN_DIR": "binary directory", "LIB_DIR": "library directory",
    "PREFIX": "install prefix", "DESTDIR": "staging root for install",
    "BINDIR": "install bin dir", "VPATH": "search path for prerequisites",
    "SHELL": "shell used for recipes", "MAKEFLAGS": "flags passed to make",
    ".DEFAULT_GOAL": "default target", ".RECIPEPREFIX": "recipe prefix char",
    "VERBOSE": "verbosity switch", "DEBUG": "debug switch", "Q": "quiet prefix (@)",
    "PKG_CONFIG": "pkg-config binary", "MAKE": "make binary", "CURDIR": "current dir",
    "MAKECMDGOALS": "goals given on cmd line", "MAKEFILE_LIST": "parsed makefiles",
    "OS": "operating system", "UNAME_S": "uname -s",
}
AUTO_VARS = {
    "@": "target name", "<": "first prerequisite", "^": "all prerequisites (unique)",
    "+": "all prerequisites", "?": "newer prerequisites", "*": "stem of pattern",
    "|": "order-only prerequisites", "%": "archive member",
}
AUTO_VARS_PAREN = {"@D": "dir of target", "@F": "file of target", "<D": "dir of first prereq",
                   "<F": "file of first prereq", "^D": "dirs of prereqs", "^F": "files of prereqs"}
MAKE_FUNCS = {
    "subst": "from,to,text", "patsubst": "pattern,replacement,text", "strip": "trim spaces",
    "findstring": "find,in", "filter": "patterns,text", "filter-out": "patterns,text",
    "sort": "sort & dedupe", "word": "n,text", "wordlist": "s,e,text", "words": "count",
    "firstword": "first word", "lastword": "last word", "dir": "directory part",
    "notdir": "file part", "suffix": "suffixes", "basename": "strip suffix",
    "addsuffix": "suffix,names", "addprefix": "prefix,names", "join": "join lists",
    "wildcard": "glob pattern", "realpath": "canonical path", "abspath": "absolute path",
    "if": "cond,then,else", "or": "first non-empty", "and": "all non-empty",
    "foreach": "var,list,text", "call": "function,args", "eval": "parse as makefile",
    "file": "read/write file", "value": "raw value", "origin": "where defined",
    "flavor": "recursive/simple", "shell": "run shell command", "error": "fatal error",
    "warning": "warning", "info": "print message",
}
# flag -> (description, exclusive group or None)
_WARN = {
    "-Wall": ("common warnings", None), "-Wextra": ("extra warnings", None),
    "-Wpedantic": ("strict ISO", None), "-Werror": ("warnings are errors", None),
    "-Wshadow": ("shadowed variables", None), "-Wconversion": ("implicit conversions", None),
    "-Wformat=2": ("printf checks", None), "-Wno-unused-parameter": ("silence unused params", None),
}
_OPT = {
    "-O0": ("no optimisation", "opt"), "-O1": ("basic optimisation", "opt"),
    "-O2": ("standard optimisation", "opt"), "-O3": ("aggressive optimisation", "opt"),
    "-Os": ("optimise for size", "opt"), "-Ofast": ("fast, non-strict math", "opt"),
    "-Og": ("optimise for debugging", "opt"),
}
_DBG = {"-g": ("debug info", "dbg"), "-g3": ("max debug info", "dbg"), "-ggdb": ("gdb debug info", "dbg")}
_GEN = {
    "-fPIC": ("position independent code", None), "-flto": ("link-time optimisation", None),
    "-march=native": ("tune for this CPU", None), "-pthread": ("POSIX threads", None),
    "-fno-omit-frame-pointer": ("better profiles", None),
    "-fstack-protector-strong": ("stack protector", None), "-fopenmp": ("OpenMP", None),
    "-fsanitize=address": ("AddressSanitizer", None), "-fsanitize=undefined": ("UBSan", None),
    "-fsanitize=thread": ("ThreadSanitizer", None),
}
_STD_C = {f"-std={s}": ("C standard", "std") for s in ("c99", "c11", "c17", "c23", "gnu11", "gnu17")}
_STD_CXX = {f"-std={s}": ("C++ standard", "std") for s in
            ("c++11", "c++14", "c++17", "c++20", "c++23", "gnu++17", "gnu++20")}
FLAG_SETS = {
    "CFLAGS": {**_STD_C, **_OPT, **_DBG, **_WARN, **_GEN},
    "CXXFLAGS": {**_STD_CXX, **_OPT, **_DBG, **_WARN, **_GEN},
    "CPPFLAGS": {
        "-MMD": ("generate .d files", None), "-MP": ("phony targets for headers", None),
        "-MD": ("generate .d (incl. system)", None), "-DDEBUG": ("define DEBUG", None),
        "-DNDEBUG": ("disable asserts", None), "-D_GNU_SOURCE": ("GNU extensions", None),
        "-D_POSIX_C_SOURCE=200809L": ("POSIX.1-2008", None), "-Iinclude": ("include/ dir", None),
        "-I.": ("current dir", None), "-Isrc": ("src/ dir", None),
    },
    "LDFLAGS": {
        "-L.": ("search ./ for libs", None), "-L/usr/local/lib": ("local libs", None),
        "-static": ("static link", None), "-s": ("strip symbols", None), "-flto": ("LTO", None),
        "-pthread": ("POSIX threads", None), "-fsanitize=address": ("AddressSanitizer", None),
        "-fsanitize=undefined": ("UBSan", None), "-Wl,--gc-sections": ("drop unused sections", None),
        "-Wl,-rpath,.": ("runtime path ./", None), "-rdynamic": ("export symbols", None),
        "-shared": ("shared library", None),
    },
    "LDLIBS": {
        "-lm": ("math", None), "-lpthread": ("threads", None), "-ldl": ("dlopen", None),
        "-lrt": ("realtime", None), "-lstdc++": ("C++ stdlib", None), "-lz": ("zlib", None),
        "-lssl": ("OpenSSL", None), "-lcrypto": ("libcrypto", None), "-lSDL2": ("SDL2", None),
        "-lncurses": ("ncurses", None), "-lcurl": ("libcurl", None), "-lsqlite3": ("SQLite", None),
    },
}
ALL_FLAGS: dict = {}
for _s in FLAG_SETS.values():
    for _f, (_d, _g) in _s.items():
        ALL_FLAGS.setdefault(_f, _d)
ALL_FLAGS.update({
    "-c": "compile only", "-o": "output file", "-I": "include dir", "-L": "library dir",
    "-l": "link library", "-D": "define macro", "-U": "undefine macro", "-E": "preprocess only",
    "-S": "emit assembly", "-MF": "dependency file", "-MT": "dependency target",
    "-MM": "deps w/o system headers", "-shared": "shared library", "-rdynamic": "export symbols",
    "-Wl,": "pass to linker", "-fsyntax-only": "check only", "-pipe": "use pipes",
    "-Wno-": "disable warning", "-v": "verbose",
})
DEFINE_HINTS = {"-DDEBUG": "debug build", "-DNDEBUG": "release build", "-DVERSION=\\\"1.0\\\"": "version string"}
LIB_HINTS = ["-lm", "-lpthread", "-ldl", "-lrt", "-lstdc++", "-lz", "-lssl", "-lcrypto", "-lSDL2",
             "-lncurses", "-lcurl", "-lsqlite3"]
RECIPE_COMMANDS = {
    "$(CC)": "C compiler", "$(CXX)": "C++ compiler", "$(MAKE)": "recursive make", "$(RM)": "remove",
    "@echo": "quiet echo", "echo": "echo", "mkdir -p": "create dir", "rm -f": "remove files",
    "rm -rf": "remove tree", "cp": "copy", "mv": "move", "install": "install files",
    "ar rcs": "create static lib", "ranlib": "index archive", "strip": "strip binary",
    "valgrind": "memcheck", "gdb": "debugger", "./": "run local binary", "cd": "change dir",
    "size": "section sizes", "objdump -d": "disassemble", "time": "time a command",
    "test": "shell test", "gcc": "gcc", "g++": "g++", "clang": "clang", "clang++": "clang++",
    "ctags -R": "tags", "clang-format -i": "format", "cppcheck": "static analysis",
    "pkg-config": "pkg-config", "tar czf": "tarball", "$(AR)": "archiver", "cmake": "cmake",
}
VALUE_TOOLS = {
    "gcc": "GNU C", "g++": "GNU C++", "clang": "LLVM C", "clang++": "LLVM C++", "cc": "system C",
    "c++": "system C++", "ar": "archiver", "ld": "linker", "as": "assembler", "rm -f": "remove",
    "mkdir -p": "mkdir", "/bin/bash": "bash", "/bin/sh": "sh", "ccache gcc": "ccache gcc",
    "ccache g++": "ccache g++", "build": "build dir", "bin": "bin dir", "src": "src dir",
    "include": "include dir", "obj": "obj dir", "app": "binary name", "main.c": "file",
}
COMMON_TARGETS = {
    "all": "default target", "run": "run the program", "clean": "remove build artefacts",
    "distclean": "remove everything generated", "debug": "debug build", "release": "release build",
    "install": "install", "uninstall": "uninstall", "test": "run tests", "check": "run checks",
    "format": "format sources", "lint": "static analysis", "docs": "documentation",
    "help": "list targets", "dist": "create tarball", "tags": "ctags", "rebuild": "clean + all",
    "$(BUILD_DIR)": "build directory", "$(TARGET)": "main binary",
    "%.o": "object pattern", "%.d": "dep pattern", "%.c": "C source pattern",
    "%.cpp": "C++ source pattern", "%.cc": "C++ source pattern", "%.h": "header pattern",
    "%.hpp": "header pattern", "%.a": "static lib pattern", "%.so": "shared lib pattern",
}
DIRECTIVES = {
    "ifeq": "if equal", "ifneq": "if not equal", "ifdef": "if defined", "ifndef": "if not defined",
    "else": "else branch", "endif": "end conditional", "include": "include file",
    "-include": "include if present", "define": "multi-line variable", "endef": "end define",
    "export": "export variable", "override": "override cmd-line value", "vpath": "search path",
    "undefine": "undefine variable",
}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".idea", ".vscode"}
SRC_EXT = {".c", ".cc", ".cpp", ".cxx"}


@dataclass
class Cand:
    insert: str  # replacement for the token
    label: str
    detail: str = ""


def path_candidates(prefix: str, cwd: Path, dirs_only: bool = False, limit: int = 60) -> list:
    d, _, base = prefix.rpartition("/")
    folder = Path("/" + d) if prefix.startswith("/") and not d else (cwd / d if d else cwd)
    if prefix.startswith("/") and d:
        folder = Path(d)
    out = []
    try:
        entries = sorted(os.scandir(folder), key=lambda e: (not e.is_dir(), e.name.lower()))
    except OSError:
        return out
    for e in entries:
        if e.name in SKIP_DIRS or not e.name.startswith(base):
            continue
        if e.name.startswith(".") and not base.startswith("."):
            continue
        is_dir = e.is_dir()
        if dirs_only and not is_dir:
            continue
        shown = (f"{d}/" if d or prefix.startswith("/") else "") + e.name + ("/" if is_dir else "")
        out.append(Cand(shown, shown, "dir" if is_dir else "file"))
        if len(out) >= limit:
            break
    return out


class CompletionEngine:
    """Context-aware candidates for variable names, values, prereqs and recipes."""

    def __init__(self, mk_getter, cwd: Path) -> None:
        self._mk = mk_getter
        self.cwd = cwd

    # -- tokenisation -------------------------------------------------------
    @staticmethod
    def split_token(before: str):
        """Return (start, token, mode) for the thing being typed at end of `before`."""
        # find last unclosed $( or ${
        opens, i = [], 0
        while i < len(before):
            if before[i] == "$" and i + 1 < len(before) and before[i + 1] in "({":
                opens.append(i + 1)
                i += 2
                continue
            if before[i] in ")}" and opens:
                opens.pop()
            i += 1
        if opens:
            inner_start = opens[-1] + 1
            inner = before[inner_start:]
            if not re.search(r"[\s,():]", inner):
                return inner_start, inner, "varref"
        m = re.search(r"[^\s'\";|&<>]*$", before)
        start = m.start()
        tok = before[start:]
        if tok.startswith("$"):
            return start, tok, "dollar"
        if tok.startswith("-"):
            return start, tok, "flag"
        return start, tok, "word"

    # -- candidates ---------------------------------------------------------
    def var_cands(self) -> list:
        mk = self._mk()
        seen, out = set(), []
        for n in mk.var_names():
            seen.add(n)
            out.append((n, "defined"))
        for n, d in COMMON_VARS.items():
            if n not in seen:
                out.append((n, d))
        return out

    def complete(self, kind: str, before: str, after: str = "", force: bool = False):
        """Return (start, token, [Cand]) for text before the cursor."""
        mk = self._mk()
        if kind == "varname":
            tok = before
            out = [Cand(n, n, d) for n, d in self.var_cands() if n.lower().startswith(tok.lower())]
            return 0, tok, self._finish(tok, out, force, case=False)

        start, tok, mode = self.split_token(before)
        close = "" if after.startswith(")") or after.startswith("}") else ")"
        cands: list = []

        if mode == "varref":
            for n, d in self.var_cands():
                cands.append(Cand(n + close, n, "variable · " + d))
            for n, d in AUTO_VARS_PAREN.items():
                cands.append(Cand(n + close, n, "automatic · " + d))
            for n, d in MAKE_FUNCS.items():
                cands.append(Cand(n + " ", n, "function · " + d))
            lc = tok.lower()
            cands = [c for c in cands if c.label.lower().startswith(lc)] or \
                    ([c for c in cands if lc in c.label.lower()] if len(tok) > 1 else [])
            return start, tok, self._finish(tok, cands, force, prefix_checked=True, case=False)

        if mode == "dollar":
            for n, d in self.var_cands():
                cands.append(Cand(f"$({n})", f"$({n})", d))
            for n, d in AUTO_VARS.items():
                cands.append(Cand(f"${n}", f"${n}", "automatic · " + d))
            cands.append(Cand("$(MAKE)", "$(MAKE)", "recursive make"))
            return start, tok, self._finish(tok, cands, force)

        if mode == "flag":
            if tok.startswith("-I") or tok.startswith("-L"):
                cands += [Cand(tok[:2] + c.insert, tok[:2] + c.label, c.detail)
                          for c in path_candidates(tok[2:], self.cwd, dirs_only=True)]
                if tok[2:] == "" or not cands:
                    cands += [Cand(tok[:2] + ".", tok[:2] + ".", "current dir")]
            if tok.startswith("-l"):
                cands += [Cand(f, f, "library") for f in LIB_HINTS]
            if tok.startswith("-D"):
                cands += [Cand(f, f, d) for f, d in DEFINE_HINTS.items()]
            cands += [Cand(f, f, d) for f, d in ALL_FLAGS.items()]
            return start, tok, self._finish(tok, cands, force)

        # plain word -------------------------------------------------------
        first_word = before[:start].strip(" \t") == "" or before[:start].strip(" \t@-+") == ""
        if kind == "recipe":
            if first_word:
                cands += [Cand(c, c, d) for c, d in RECIPE_COMMANDS.items()]
        elif kind == "raw":
            if first_word:
                cands += [Cand(c, c, d) for c, d in DIRECTIVES.items()]
        elif kind == "value":
            cands += [Cand(c, c, d) for c, d in VALUE_TOOLS.items()]
        if kind in ("targets", "prereqs"):
            cands += [Cand(c, c, d) for c, d in COMMON_TARGETS.items()]
            if kind == "prereqs":
                cands += [Cand(t, t, "target") for t in mk.target_names()]
            for stem in self._source_stems():
                cands.append(Cand(stem + ".o", stem + ".o", "object"))
        if "$" not in tok:
            cands += path_candidates(tok, self.cwd)
        return start, tok, self._finish(tok, cands, force)

    def _source_stems(self) -> list:
        stems = []
        for folder in (self.cwd, self.cwd / "src"):
            try:
                for e in os.scandir(folder):
                    if os.path.splitext(e.name)[1] in SRC_EXT:
                        rel = (folder.name + "/" if folder != self.cwd else "") + os.path.splitext(e.name)[0]
                        stems.append(rel)
            except OSError:
                pass
        return stems

    @staticmethod
    def _finish(tok, cands, force, prefix_checked=False, case=True, limit=12) -> list:
        seen, out = set(), []
        for c in cands:
            if not prefix_checked:
                a, b = (c.label, tok) if case else (c.label.lower(), tok.lower())
                if not a.startswith(b):
                    continue
            if c.insert in seen or (c.insert == tok and not force):
                continue
            seen.add(c.insert)
            out.append(c)
            if len(out) >= limit:
                break
        if not tok and not force:
            return []
        return out


# ════════════════════════════════════════════════════════════════════════════
#  Widgets
# ════════════════════════════════════════════════════════════════════════════


class CompletionPopup(OptionList):
    can_focus = False


class CInput(Input):
    """Input that takes part in autocompletion."""

    def __init__(self, *args, kind: str = "value", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.kind = kind

    def on_key(self, event: events.Key) -> None:
        if self.app.completion_key(self, event):  # type: ignore[attr-defined]
            event.stop()
            event.prevent_default()


class CTextArea(TextArea):
    """TextArea that takes part in autocompletion."""

    def __init__(self, *args, kind: str = "recipe", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.kind = kind

    def on_key(self, event: events.Key) -> None:
        if self.app.completion_key(self, event):  # type: ignore[attr-defined]
            event.stop()
            event.prevent_default()


class ConfirmScreen(ModalScreen):
    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, message: str, options: list) -> None:
        super().__init__()
        self.message, self.options = message, options

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(self.message, classes="dlg-title")
            with Horizontal(classes="dlg-buttons"):
                for i, (label, _v) in enumerate(self.options):
                    yield Button(label, id=f"opt{i}", variant="primary" if i == 0 else "default")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(self.options[int(event.button.id[3:])][1])

    def action_cancel(self) -> None:
        self.dismiss(None)


class TemplateScreen(ModalScreen):
    BINDINGS = [("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label("Start from a template", classes="dlg-title")
            yield OptionList(
                Option("C project      (gcc, src/ -> build/, auto deps)", id="c"),
                Option("C++ project    (g++, src/ -> build/, auto deps)", id="cpp"),
                Option("Empty Makefile", id="empty"),
            )
            yield Label("Enter selects · Esc cancels (current content is replaced; Ctrl+Z undoes)", classes="hint")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class FlagsScreen(ModalScreen):
    """Compiler-option picker: toggles known flags inside CFLAGS/CXXFLAGS/..."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, mk: Makefile) -> None:
        super().__init__()
        self.mk = mk
        self._prev: set = set()
        self._guard = False

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label("Compiler options", classes="dlg-title")
            yield Select([(n, n) for n in FLAG_SETS], value="CFLAGS", allow_blank=False, id="fl-var")
            yield SelectionList(id="fl-list")
            yield Label("Space toggles · -O/-std/-g groups are exclusive · unknown flags are kept", classes="hint")
            with Horizontal(classes="dlg-buttons"):
                yield Button("Apply", id="fl-apply", variant="primary")
                yield Button("Cancel", id="fl-cancel")

    def on_mount(self) -> None:
        self._fill("CFLAGS")

    def _current_tokens(self, name: str) -> list:
        v = self.mk.get_var(name)
        return split_words(v.value) if v else []

    def _fill(self, name: str) -> None:
        sl = self.query_one("#fl-list", SelectionList)
        cur = set(self._current_tokens(name))
        self._guard = True
        sl.clear_options()
        for flag, (desc, _g) in FLAG_SETS[name].items():
            sl.add_option(Selection(f"{flag:<26} {desc}", flag, flag in cur))
        self._prev = set(sl.selected)
        self._guard = False

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.value is not Select.BLANK:
            self._fill(str(event.value))

    def on_selection_list_selected_changed(self, event: SelectionList.SelectedChanged) -> None:
        if self._guard:
            return
        name = str(self.query_one("#fl-var", Select).value)
        sel = set(event.selection_list.selected)
        added = sel - self._prev
        groups = FLAG_SETS[name]
        self._guard = True
        for flag in added:
            g = groups.get(flag, (None, None))[1]
            if g:
                for other, (_d, og) in groups.items():
                    if og == g and other != flag and other in sel:
                        event.selection_list.deselect(other)
                        sel.discard(other)
        self._guard = False
        self._prev = sel

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "fl-cancel":
            self.dismiss(None)
            return
        name = str(self.query_one("#fl-var", Select).value)
        known = FLAG_SETS[name]
        selected = set(self.query_one("#fl-list", SelectionList).selected)
        kept = [t for t in self._current_tokens(name) if t not in known or t in selected]
        kept += [f for f in known if f in selected and f not in kept]
        self.dismiss((name, " ".join(kept)))

    def action_cancel(self) -> None:
        self.dismiss(None)


class RunScreen(ModalScreen):
    BINDINGS = [("escape", "close", "Close")]

    def __init__(self, makefile_text: str, target: str, cwd: Path) -> None:
        super().__init__()
        self.text, self.target, self.cwd = makefile_text, target, cwd
        self.proc = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog huge"):
            yield Label(f"make {self.target}".strip(), id="run-title", classes="dlg-title")
            yield RichLog(id="run-log", wrap=True, markup=False, highlight=False)
            with Horizontal(classes="dlg-buttons"):
                yield Button("Close", id="run-close", variant="primary")

    def on_mount(self) -> None:
        self.run_worker(self._run(), exclusive=True)

    async def _run(self) -> None:
        log = self.query_one("#run-log", RichLog)
        if not shutil.which("make"):
            log.write(Text("`make` was not found in PATH.", style="red"))
            return
        tmp = tempfile.NamedTemporaryFile("w", dir=self.cwd, prefix=".mktui-", suffix=".mk", delete=False)
        try:
            tmp.write(self.text)
            tmp.close()
            args = ["make", "-f", tmp.name] + ([self.target] if self.target else [])
            self.proc = await asyncio.create_subprocess_exec(
                *args, cwd=self.cwd, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            assert self.proc.stdout
            async for raw in self.proc.stdout:
                log.write(Text.from_ansi(raw.decode(errors="replace").rstrip("\n")))
            rc = await self.proc.wait()
            log.write(Text(f"\n[exit status {rc}]", style="green" if rc == 0 else "bold red"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover
            log.write(Text(f"error: {exc}", style="red"))
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def _stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.action_close()

    def action_close(self) -> None:
        self._stop()
        self.dismiss(None)


# ════════════════════════════════════════════════════════════════════════════
#  Templates
# ════════════════════════════════════════════════════════════════════════════

TEMPLATE = """\
# Makefile generated by makefile_tui
{{CC}} := {{COMPILER}}
{{FLAGS}} := -Wall -Wextra -std={{STD}} -O2
CPPFLAGS := -MMD -MP -Iinclude
LDFLAGS :=
LDLIBS := -lm
TARGET := app
SRC_DIR := src
BUILD_DIR := build
SRCS := $(wildcard $(SRC_DIR)/*.{{EXT}})
OBJS := $(SRCS:$(SRC_DIR)/%.{{EXT}}=$(BUILD_DIR)/%.o)
DEPS := $(OBJS:.o=.d)

all: $(BUILD_DIR)/$(TARGET)

$(BUILD_DIR)/$(TARGET): $(OBJS) | $(BUILD_DIR)
\t$({{CC}}) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.{{EXT}} | $(BUILD_DIR)
\t$({{CC}}) $(CPPFLAGS) $({{FLAGS}}) -c $< -o $@

$(BUILD_DIR):
\tmkdir -p $@

run: all
\t./$(BUILD_DIR)/$(TARGET)

debug: {{FLAGS}} += -g -O0
debug: all

clean:
\t$(RM) -r $(BUILD_DIR)

-include $(DEPS)

.PHONY: all run debug clean
"""


def make_template(lang: str) -> Makefile:
    if lang == "empty":
        return Makefile()
    c = lang == "c"
    text = TEMPLATE
    for k, v in {
        "{{CC}}": "CC" if c else "CXX", "{{FLAGS}}": "CFLAGS" if c else "CXXFLAGS",
        "{{COMPILER}}": "gcc" if c else "g++", "{{STD}}": "c11" if c else "c++17",
        "{{EXT}}": "c" if c else "cpp",
    }.items():
        text = text.replace(k, v)
    return Makefile.parse(text)


# ════════════════════════════════════════════════════════════════════════════
#  Application
# ════════════════════════════════════════════════════════════════════════════


def find_makefile(cwd: Path):
    for name in ("GNUmakefile", "makefile", "Makefile"):
        if (cwd / name).is_file():
            return cwd / name
    return None


class MakefileApp(App):
    TITLE = "makefile_tui"

    CSS = """
    Screen { layers: default overlay; }
    #main { height: 1fr; }
    .pane { border: round $primary-darken-1; padding: 0 1; height: 100%; }
    .pane:focus-within { border: round $accent; }
    #targets-pane { width: 27%; min-width: 32; }
    #vars-pane { width: 37%; }
    #right-pane { width: 1fr; }
    #rules, #vars { height: 1fr; }
    .btnrow { height: 1; margin-top: 1; }
    Button.mini { height: 1; min-width: 3; border: none; padding: 0 1; margin-right: 0; }
    TabbedContent { height: 1fr; }
    TabbedContent ContentSwitcher { height: 1fr; }
    TabPane { height: 1fr; padding: 0; }
    #editor-switch { height: 1fr; }
    #vars-pane Input, #form-rule Input { margin: 0; }
    #v-row { height: 3; }
    #v-op { height: 3; min-width: 6; margin-right: 1; border: tall $primary-darken-1; }
    #v-value { width: 1fr; }
    #form-rule, #form-raw { height: 100%; }
    #r-recipe, #r-raw { height: 1fr; min-height: 4; }
    #r-bottom { height: 3; }
    #r-comment { width: 1fr; }
    #preview { height: 1fr; }
    #form-none { padding: 1 2; color: $text-muted; }
    #popup {
        layer: overlay; display: none; width: 52; height: auto; max-height: 10;
        border: round $accent; background: $surface;
    }
    .dialog { width: 64; height: auto; max-height: 90%; border: thick $accent; background: $surface;
              padding: 1 2; }
    .dialog.wide { width: 74; }
    .dialog.huge { width: 90%; height: 85%; }
    ConfirmScreen, TemplateScreen, FlagsScreen, RunScreen { align: center middle; }
    .dlg-title { text-style: bold; margin-bottom: 1; }
    .hint { color: $text-muted; margin-top: 1; }
    .dlg-buttons { height: auto; margin-top: 1; align-horizontal: right; }
    .dlg-buttons Button { margin-left: 1; }
    #fl-list { height: 18; }
    #run-log { height: 1fr; border: round $primary-darken-1; }
    """

    BINDINGS = [
        Binding("ctrl+s", "save", "Save"),
        Binding("ctrl+q", "quit_app", "Quit", priority=True),
        Binding("ctrl+r", "run_target", "Run"),
        Binding("ctrl+o", "flags", "Flags"),
        Binding("ctrl+t", "template", "Template"),
        Binding("ctrl+z", "undo", "Undo"),
        Binding("f2", "new", "New"),
        Binding("f3", "delete", "Delete"),
        Binding("f4", "move(-1)", "Up", show=False),
        Binding("f5", "move(1)", "Down", show=False),
        Binding("f8", "toggle_preview", "Preview"),
    ]

    def __init__(self, path: Path | None = None, cwd: Path | None = None) -> None:
        super().__init__()
        self.cwd = cwd or Path.cwd()
        self.path: Path = path or find_makefile(self.cwd) or (self.cwd / "Makefile")
        self.existed = self.path.is_file()
        self.mk = Makefile()
        self.saved_text = ""
        self.sel_rule = None
        self.sel_var = None
        self.undo_stack: list = []
        self.engine = CompletionEngine(lambda: self.mk, self.cwd)
        # completion state
        self._c_widget = None
        self._c_start = 0
        self._c_cands: list = []
        self._c_suppress = False

    # ── composition ─────────────────────────────────────────────────────────
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            with Vertical(id="targets-pane", classes="pane") as p:
                p.border_title = "Targets"
                yield OptionList(id="rules")
                with Horizontal(classes="btnrow"):
                    yield Button("+Rule", id="add-rule", classes="mini")
                    yield Button("+Inc", id="add-include", classes="mini")
                    yield Button("+If", id="add-cond", classes="mini")
                    yield Button("Del", id="del-rule", classes="mini")
                    yield Button("▲", id="up-rule", classes="mini")
                    yield Button("▼", id="down-rule", classes="mini")
            with Vertical(id="vars-pane", classes="pane") as p:
                p.border_title = "Variables"
                yield DataTable(id="vars", cursor_type="row", zebra_stripes=True)
                with Horizontal(classes="btnrow"):
                    yield Button("+Var", id="add-var", classes="mini")
                    yield Button("Del", id="del-var", classes="mini")
                    yield Button("▲", id="up-var", classes="mini")
                    yield Button("▼", id="down-var", classes="mini")
                    yield Button("Flags…", id="flags-btn", classes="mini")
                name = CInput(placeholder="NAME", kind="varname", id="v-name")
                name.border_title = "Name"
                yield name
                with Horizontal(id="v-row"):
                    yield Button(":=", id="v-op")
                    value = CInput(placeholder="value", kind="value", id="v-value")
                    value.border_title = "Value"
                    yield value
            with Vertical(id="right-pane", classes="pane") as p:
                p.border_title = "Editor / Preview"
                with TabbedContent(id="tabs"):
                    with TabPane("Editor", id="tab-editor"):
                        with ContentSwitcher(id="editor-switch", initial="form-none"):
                            yield Static(
                                "Select or create a target on the left.\n\n"
                                "F2 new · F3 delete · F4/F5 move\n"
                                "Ctrl+T template · Ctrl+O compiler flags\n"
                                "Autocomplete: type, then Tab accepts (Ctrl+Space forces).",
                                id="form-none",
                            )
                            with Vertical(id="form-rule"):
                                t = CInput(kind="targets", id="r-targets", placeholder="all  |  clean  |  %.o")
                                t.border_title = "Target(s)"
                                yield t
                                pr = CInput(kind="prereqs", id="r-prereqs", placeholder="prerequisites  [| order-only]")
                                pr.border_title = "Prerequisites"
                                yield pr
                                rc = CTextArea(kind="recipe", id="r-recipe", soft_wrap=False, show_line_numbers=True)
                                rc.border_title = "Commands (one per line, tab added automatically)"
                                yield rc
                                with Horizontal(id="r-bottom"):
                                    yield Checkbox(".PHONY", id="r-phony")
                                    cm = CInput(kind="value", id="r-comment", placeholder="comment")
                                    cm.border_title = "Comment"
                                    yield cm
                            with Vertical(id="form-raw"):
                                yield Label("", id="raw-kind")
                                yield CTextArea(kind="raw", id="r-raw", soft_wrap=False, show_line_numbers=True)
                    with TabPane("Preview", id="tab-preview"):
                        yield TextArea(id="preview", read_only=True, show_line_numbers=True, soft_wrap=False)
        yield CompletionPopup(id="popup")
        yield Footer()

    # ── startup ─────────────────────────────────────────────────────────────
    def on_mount(self) -> None:
        table = self.query_one("#vars", DataTable)
        table.add_column("Name", key="name", width=14)
        table.add_column("Op", key="op", width=3)
        table.add_column("Value", key="value")
        if self.existed:
            try:
                self.mk = Makefile.parse(self.path.read_text())
                self.saved_text = self.mk.generate()
            except OSError as exc:
                self.notify(f"Cannot read {self.path}: {exc}", severity="error")
        self.refresh_all()
        self.update_title()
        self.query_one("#rules").focus()
        if not self.existed:
            self.push_screen(TemplateScreen(), self._template_chosen_initial)

    def _template_chosen_initial(self, choice) -> None:
        if choice:
            self.mk = make_template(choice)
            self.refresh_all()
            self.update_title()

    # ── refresh helpers ─────────────────────────────────────────────────────
    def refresh_all(self, sel_rule=None, sel_var=None) -> None:
        self.rebuild_rules(sel_rule)
        self.rebuild_vars(sel_var)
        self.refresh_preview()

    @staticmethod
    def _clip(s: str, n: int = 40) -> str:
        s = s.replace("\n", " ⏎ ")
        return s if len(s) <= n else s[: n - 1] + "…"

    def rule_label(self, it) -> Text:
        t = Text(no_wrap=True, overflow="ellipsis")
        if isinstance(it, Rule):
            t.append(it.targets or "(unnamed)", style="bold")
            if it.is_pattern:
                t.append("  pattern", style="magenta")
            if self.mk.is_phony(it):
                t.append("  phony", style="cyan")
        else:
            style = {"include": "green", "cond": "yellow", "define": "magenta", "comment": "dim"}.get(it.kind, "")
            tag = {"include": "inc", "cond": "if ", "define": "def", "comment": " # ", "other": "raw"}[it.kind]
            t.append(tag + " ", style=style or "dim")
            t.append(self._clip(it.text.split("\n")[0].strip(), 38), style="dim" if it.kind == "comment" else style)
        return t

    def rebuild_rules(self, select=None) -> None:
        ol = self.query_one("#rules", OptionList)
        items = self.mk.listed()
        old = ol.highlighted or 0
        ol.clear_options()
        ol.add_options([Option(self.rule_label(it), id=str(it.uid)) for it in items])
        if items:
            idx = items.index(select) if select in items else min(old, len(items) - 1)
            ol.highlighted = idx
            self.sel_rule = items[idx]
        else:
            self.sel_rule = None
        self.show_form()

    def rebuild_vars(self, select=None) -> None:
        table = self.query_one("#vars", DataTable)
        items = self.mk.vars()
        old = table.cursor_row if table.row_count else 0
        table.clear()
        for v in items:
            table.add_row(v.prefix + v.name, v.op, v.value, key=str(v.uid))
        if items:
            idx = items.index(select) if select in items else min(old, len(items) - 1)
            table.move_cursor(row=idx)
            self.sel_var = items[idx]
        else:
            self.sel_var = None
        self.load_var_form()

    def refresh_preview(self) -> None:
        if self.query_one("#tabs", TabbedContent).active == "tab-preview":
            self.query_one("#preview", TextArea).load_text(self.mk.generate())

    def update_title(self) -> None:
        dirty = self.mk.generate() != self.saved_text
        self.sub_title = f"{self.path.name}{' *' if dirty else ''}"

    def touch(self) -> None:
        self.refresh_preview()
        self.update_title()

    # ── forms ───────────────────────────────────────────────────────────────
    def show_form(self) -> None:
        sw = self.query_one("#editor-switch", ContentSwitcher)
        it = self.sel_rule
        if isinstance(it, Rule):
            sw.current = "form-rule"
            self.query_one("#r-targets", Input).value = it.targets
            self.query_one("#r-prereqs", Input).value = it.prereqs
            self.query_one("#r-recipe", TextArea).load_text("\n".join(it.recipe))
            self.query_one("#r-phony", Checkbox).value = self.mk.is_phony(it)
            self.query_one("#r-comment", Input).value = self._comment_text(it)
        elif isinstance(it, Raw):
            sw.current = "form-raw"
            labels = {"include": "include directive", "cond": "conditional block (ifeq/ifdef ... endif)",
                      "define": "define ... endef block", "comment": "comment block", "other": "raw makefile text"}
            self.query_one("#raw-kind", Label).update(f"Raw: {labels[it.kind]}")
            self.query_one("#r-raw", TextArea).load_text(it.text)
        else:
            sw.current = "form-none"

    @staticmethod
    def _comment_text(it) -> str:
        return " / ".join(l.lstrip("# ").rstrip() for l in it.comment)

    def load_var_form(self) -> None:
        v = self.sel_var
        self.query_one("#v-name", Input).value = v.name if v else ""
        self.query_one("#v-value", Input).value = v.value if v else ""
        self.query_one("#v-op", Button).label = v.op if v else ":="

    # ── selection events ────────────────────────────────────────────────────
    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option_list.id == "rules" and event.option.id is not None:
            it = self.mk.find(int(event.option.id))
            if it is not None and it is not self.sel_rule:
                self.sel_rule = it
                self.show_form()
        elif event.option_list.id == "popup":
            pass

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id == "popup":
            self.accept_completion(event.option_index)
        elif event.option_list.id == "rules":
            sw = self.query_one("#editor-switch", ContentSwitcher)
            target = "#r-targets" if sw.current == "form-rule" else "#r-raw"
            if sw.current != "form-none":
                self.query_one(target).focus()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None and event.row_key.value is not None:
            v = self.mk.find(int(event.row_key.value))
            if v is not None and v is not self.sel_var:
                self.sel_var = v
                self.load_var_form()

    # ── edit events ─────────────────────────────────────────────────────────
    def on_input_changed(self, event: Input.Changed) -> None:
        inp, val = event.input, event.value
        changed = False
        if inp.id == "v-name" and self.sel_var and self.sel_var.name != val:
            self.sel_var.name = val
            self._var_cell("name", self.sel_var.prefix + val)
            changed = True
        elif inp.id == "v-value" and self.sel_var and self.sel_var.value != val:
            self.sel_var.value = val
            self._var_cell("value", val)
            changed = True
        elif isinstance(self.sel_rule, Rule):
            r = self.sel_rule
            if inp.id == "r-targets" and r.targets != val:
                was = self.mk.is_phony(r)
                if was:
                    self.mk.set_phony(r, False)
                r.targets = val
                if was:
                    self.mk.set_phony(r, True)
                self._relabel(r)
                changed = True
            elif inp.id == "r-prereqs" and r.prereqs != val:
                r.prereqs = val
                changed = True
            elif inp.id == "r-comment" and self._comment_text(r) != val:
                r.comment = [f"# {val}"] if val.strip() else []
                changed = True
        if changed:
            self.touch()
            if inp.has_focus:
                self.trigger_completion(inp)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        ta = event.text_area
        text = ta.text
        changed = False
        if ta.id == "r-recipe" and isinstance(self.sel_rule, Rule):
            new = text.split("\n") if text else []
            if new != self.sel_rule.recipe:
                self.sel_rule.recipe = new
                changed = True
        elif ta.id == "r-raw" and isinstance(self.sel_rule, Raw):
            if self.sel_rule.text != text:
                self.sel_rule.text = text
                self._relabel(self.sel_rule)
                changed = True
        if changed:
            self.touch()
            if ta.has_focus:
                self.trigger_completion(ta)

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        r = self.sel_rule
        if event.checkbox.id == "r-phony" and isinstance(r, Rule) and self.mk.is_phony(r) != event.value:
            self.mk.set_phony(r, event.value)
            self._relabel(r)
            self.touch()

    def _relabel(self, it) -> None:
        try:
            self.query_one("#rules", OptionList).replace_option_prompt(str(it.uid), self.rule_label(it))
        except Exception:
            pass

    def _var_cell(self, col: str, value: str) -> None:
        try:
            self.query_one("#vars", DataTable).update_cell(str(self.sel_var.uid), col, value)
        except Exception:
            pass

    # ── buttons ─────────────────────────────────────────────────────────────
    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "add-rule":
            self.add_rule()
        elif bid == "add-include":
            self.add_raw("include", "-include $(DEPS)")
        elif bid == "add-cond":
            self.add_raw("cond", "ifeq ($(DEBUG),1)\nCFLAGS += -g -O0\nelse\nCFLAGS += -O2\nendif")
        elif bid == "del-rule":
            self.delete_rule()
        elif bid == "up-rule":
            self.move_rule(-1)
        elif bid == "down-rule":
            self.move_rule(1)
        elif bid == "add-var":
            self.add_var()
        elif bid == "del-var":
            self.delete_var()
        elif bid == "up-var":
            self.move_var(-1)
        elif bid == "down-var":
            self.move_var(1)
        elif bid == "flags-btn":
            self.action_flags()
        elif bid == "v-op":
            self.cycle_op()

    def cycle_op(self) -> None:
        v = self.sel_var
        if not v:
            return
        v.op = ASSIGN_OPS[(ASSIGN_OPS.index(v.op) + 1) % len(ASSIGN_OPS)] if v.op in ASSIGN_OPS else ":="
        self.query_one("#v-op", Button).label = v.op
        self._var_cell("op", v.op)
        self.touch()

    # ── structural operations (undoable) ───────────────────────────────────
    def push_undo(self) -> None:
        self.undo_stack.append(self.mk.snapshot())
        del self.undo_stack[:-50]

    def action_undo(self) -> None:
        if not self.undo_stack:
            self.notify("Nothing to undo", timeout=2)
            return
        r_uid = self.sel_rule.uid if self.sel_rule else None
        v_uid = self.sel_var.uid if self.sel_var else None
        self.mk.restore(self.undo_stack.pop())
        self.refresh_all(self.mk.find(r_uid) if r_uid else None, self.mk.find(v_uid) if v_uid else None)
        self.update_title()
        self.notify("Undone", timeout=2)

    def _insert_after(self, new, anchor) -> None:
        if anchor is not None and anchor in self.mk.items:
            self.mk.items.insert(self.mk.items.index(anchor) + 1, new)
        else:
            self.mk.items.append(new)

    def add_rule(self) -> None:
        self.push_undo()
        r = Rule(targets="new_target", recipe=["@echo \"new_target\""])
        self._insert_after(r, self.sel_rule)
        self.refresh_all(sel_rule=r)
        self.update_title()
        self.query_one("#tabs", TabbedContent).active = "tab-editor"
        inp = self.query_one("#r-targets", Input)
        inp.focus()
        inp.action_end()
        inp.select_all()

    def add_raw(self, kind: str, text: str) -> None:
        self.push_undo()
        r = Raw(text=text, kind=kind)
        self._insert_after(r, self.sel_rule)
        self.refresh_all(sel_rule=r)
        self.update_title()
        self.query_one("#tabs", TabbedContent).active = "tab-editor"
        self.query_one("#r-raw").focus()

    def add_var(self) -> None:
        self.push_undo()
        v = Var(name="NAME", op=":=", value="")
        self._insert_after(v, self.sel_var)
        self.refresh_all(sel_var=v)
        self.update_title()
        inp = self.query_one("#v-name", Input)
        inp.focus()
        inp.select_all()

    def delete_rule(self) -> None:
        it = self.sel_rule
        if it is None:
            return
        self.push_undo()
        if isinstance(it, Rule):
            self.mk.set_phony(it, False)
        self.mk.items.remove(it)
        self.refresh_all()
        self.update_title()

    def delete_var(self) -> None:
        if self.sel_var is None:
            return
        self.push_undo()
        self.mk.items.remove(self.sel_var)
        self.refresh_all()
        self.update_title()

    def _move(self, it, group: list, delta: int) -> bool:
        if it is None or it not in group:
            return False
        pos = group.index(it) + delta
        if not 0 <= pos < len(group):
            return False
        self.push_undo()
        a, b = self.mk.items.index(it), self.mk.items.index(group[pos])
        self.mk.items[a], self.mk.items[b] = self.mk.items[b], self.mk.items[a]
        return True

    def move_rule(self, delta: int) -> None:
        it = self.sel_rule
        if self._move(it, self.mk.listed(), delta):
            self.refresh_all(sel_rule=it)
            self.update_title()

    def move_var(self, delta: int) -> None:
        it = self.sel_var
        if self._move(it, self.mk.vars(), delta):
            self.refresh_all(sel_var=it)
            self.update_title()

    # ── actions ─────────────────────────────────────────────────────────────
    def _focus_in(self, pane_id: str) -> bool:
        w = self.focused
        return any(a.id == pane_id for a in (w.ancestors_with_self if w else []))

    def action_new(self) -> None:
        self.add_var() if self._focus_in("vars-pane") else self.add_rule()

    def action_delete(self) -> None:
        self.delete_var() if self._focus_in("vars-pane") else self.delete_rule()

    def action_move(self, delta: int) -> None:
        self.move_var(delta) if self._focus_in("vars-pane") else self.move_rule(delta)

    def action_toggle_preview(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        tabs.active = "tab-editor" if tabs.active == "tab-preview" else "tab-preview"

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        self.refresh_preview()

    def action_template(self) -> None:
        def chosen(choice) -> None:
            if choice:
                self.push_undo()
                self.mk = make_template(choice)
                self.refresh_all()
                self.update_title()

        self.push_screen(TemplateScreen(), chosen)

    def action_flags(self) -> None:
        def applied(result) -> None:
            if not result:
                return
            name, value = result
            self.push_undo()
            v = self.mk.get_var(name)
            if v is None:
                v = Var(name=name, op=":=", value=value)
                last = self.mk.vars()[-1] if self.mk.vars() else None
                self._insert_after(v, last) if last else self.mk.items.insert(0, v)
            else:
                v.value = value
            self.refresh_all(sel_var=v)
            self.update_title()
            self.notify(f"{name} updated", timeout=2)

        self.push_screen(FlagsScreen(self.mk), applied)

    def action_save(self) -> None:
        text = self.mk.generate()
        try:
            if self.path.is_file() and not self.path.with_name(self.path.name + ".bak").exists():
                shutil.copy2(self.path, self.path.with_name(self.path.name + ".bak"))
            self.path.write_text(text)
        except OSError as exc:
            self.notify(f"Save failed: {exc}", severity="error")
            return
        self.saved_text = text
        self.update_title()
        self.notify(f"Saved {self.path}", timeout=2)

    def action_quit_app(self) -> None:
        if self.mk.generate() == self.saved_text:
            self.exit()
            return

        def decided(choice) -> None:
            if choice == "save":
                self.action_save()
                self.exit()
            elif choice == "discard":
                self.exit()

        self.push_screen(
            ConfirmScreen("Unsaved changes", [("Save & quit", "save"), ("Discard", "discard"), ("Cancel", None)]),
            decided,
        )

    def action_run_target(self) -> None:
        target = ""
        r = self.sel_rule
        if isinstance(r, Rule):
            target = next((n for n in r.names if "%" not in n and "$" not in n), "")
        self.push_screen(RunScreen(self.mk.generate(), target, self.cwd))

    # ── autocompletion ──────────────────────────────────────────────────────
    @property
    def popup(self) -> OptionList:
        return self.query_one("#popup", OptionList)

    def _text_around_cursor(self, w):
        if isinstance(w, Input):
            return w.value[: w.cursor_position], w.value[w.cursor_position :]
        row, col = w.cursor_location
        line = w.document.get_line(row)
        return line[:col], line[col:]

    def trigger_completion(self, w, force: bool = False) -> None:
        if self._c_suppress:
            self._c_suppress = False
            return
        before, after = self._text_around_cursor(w)
        start, _tok, cands = self.engine.complete(w.kind, before, after, force)
        if not cands:
            self.hide_completion()
            return
        self._c_widget, self._c_start, self._c_cands = w, start, cands
        pop = self.popup
        pop.clear_options()
        for c in cands:
            label = Text(c.label, style="bold")
            if c.detail:
                label.append("  " + c.detail, style="dim")
            pop.add_option(Option(label))
        pop.highlighted = 0
        pop.styles.height = min(len(cands), 8) + 2
        pop.display = True
        self._place_popup(w)

    def _place_popup(self, w) -> None:
        off = w.cursor_screen_offset
        width, height = 52, min(len(self._c_cands), 8) + 2
        size = self.screen.size
        x = min(off.x, max(0, size.width - width))
        y = off.y + 1
        if y + height > size.height - 1:  # not enough room below: open above the cursor
            y = max(0, off.y - height)
        self.popup.styles.offset = (x, y)

    def hide_completion(self) -> None:
        self._c_widget = None
        self._c_cands = []
        try:
            self.popup.display = False
        except Exception:
            pass

    def accept_completion(self, index: int | None = None) -> None:
        w = self._c_widget
        if w is None or not self._c_cands:
            return
        if index is None:
            index = self.popup.highlighted or 0
        cand = self._c_cands[index]
        start = self._c_start
        self._c_suppress = True
        if isinstance(w, Input):
            pos = w.cursor_position
            w.value = w.value[:start] + cand.insert + w.value[pos:]
            w.cursor_position = start + len(cand.insert)
        else:
            row, col = w.cursor_location
            w.replace(cand.insert, (row, start), (row, col))
            w.move_cursor((row, start + len(cand.insert)))
        self.hide_completion()
        w.focus()
        # an exact insert may produce no Changed event (same text): clear the flag later
        self.set_timer(0.05, lambda: setattr(self, "_c_suppress", False))

    def completion_key(self, w, event: events.Key) -> bool:
        key = event.key
        if key in ("ctrl+space", "ctrl+@"):
            self.trigger_completion(w, force=True)
            return True
        if self._c_widget is not w or not self._c_cands:
            return False
        pop = self.popup
        if key == "down":
            pop.action_cursor_down()
            return True
        if key == "up":
            pop.action_cursor_up()
            return True
        if key == "tab":
            self.accept_completion()
            return True
        if key == "escape":
            self.hide_completion()
            return True
        if key in ("enter",) and isinstance(w, Input) and pop.highlighted not in (None, 0):
            self.accept_completion()
            return True
        return False

    def on_descendant_blur(self, event) -> None:
        if event.widget is self._c_widget:
            self.hide_completion()


# ════════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════════


def main() -> None:
    ap = argparse.ArgumentParser(description="TUI Makefile editor (Textual)")
    ap.add_argument("path", nargs="?", help="Makefile to open (default: Makefile in current directory)")
    args = ap.parse_args()
    path = Path(args.path).resolve() if args.path else None
    cwd = path.parent if path else Path.cwd()
    MakefileApp(path=path, cwd=cwd).run()


if __name__ == "__main__":
    main()
