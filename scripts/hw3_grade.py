"""Автоматические оценки для открытых заданий ДЗ №3."""

import json
import re
from decimal import Decimal
from pathlib import Path

import wasmtime

SUCCESS = b"HW3_CHECK_PASSED\n"
CODE_BLOCK = re.compile(r"^\s*\x60{3}(?:python|py)?[ \t]*\n(.*?)\n\s*\x60{3}\s*$", re.DOTALL | re.I)


class PythonGrader:
    """Каждый ответ запускается в новом экземпляре CPython/WASI."""

    def __init__(self, path: Path):
        config = wasmtime.Config()
        config.consume_fuel = True
        self.engine = wasmtime.Engine(config)
        self.module = wasmtime.Module.from_file(self.engine, path)
        self.linker = wasmtime.Linker(self.engine)
        self.linker.define_wasi()
        if not self.check("def f(): return 42", "assert f() == 42", "f"):
            raise RuntimeError("Эталонная функция не прошла проверку в CPython/WASI")

    def check(self, code: str, tests: str, name: str) -> bool:
        # Перехватываем SystemExit и смену stdout. Метка выводится после тестов.
        driver = (
            "import contextlib, io\n"
            "try:\n"
            "    with contextlib.redirect_stdout(io.StringIO()):\n"
            "        namespace = {}\n"
            f"        exec({code!r}, namespace)\n"
            f"        assert callable(namespace[{name!r}])\n"
            f"        exec({tests!r}, dict(namespace))\n"
            "except BaseException:\n"
            "    pass\n"
            "else:\n"
            f"    print({SUCCESS.decode().strip()!r})\n"
        )
        output = bytearray()

        def capture(chunk: bytes) -> int:
            output.extend(chunk[: max(0, 256 - len(output))])
            return len(chunk)

        wasi = wasmtime.WasiConfig()
        wasi.argv = ["python", "-I", "-S", "-c", driver]
        wasi.stdout_custom = capture
        wasi.stderr_custom = len
        with wasmtime.Store(self.engine) as store:
            store.set_wasi(wasi)
            store.set_fuel(500_000_000)
            store.set_limits(memory_size=64 * 1024**2, instances=1, memories=1)
            instance = self.linker.instantiate(store, self.module)
            try:
                instance.exports(store)["_start"](store)
            except wasmtime.ExitTrap as exc:
                if exc.code != 0:
                    return False
            except wasmtime.Trap:
                return False
        return output == SUCCESS


def grade(task: dict, answer: str, python: PythonGrader) -> str:
    text = answer.strip()
    if task["domain"] != "python":
        try:
            result = json.loads(text, parse_float=Decimal, parse_int=Decimal)
        except (ValueError, ArithmeticError):
            return "format"
        if not isinstance(result, dict) or set(result) != {"answer"}:
            return "format"
        value = result["answer"]
        if not isinstance(value, Decimal) or not value.is_finite():
            return "format"
        if task["domain"] == "general" and value not in (1, 2, 3, 4):
            return "format"
        correct = value == Decimal(task["target"])
    else:
        fence = CODE_BLOCK.fullmatch(text)
        code = fence[1] if fence else answer
        try:
            compile(code, "<ответ>", "exec")
        except (SyntaxError, ValueError):
            return "format"
        correct = python.check(code, task["tests"], task["entry_point"])
    return "correct" if correct else "wrong"
