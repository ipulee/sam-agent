"""Zero-dependency flat i18n catalog for SAM CLI and Web UI (English default + Indonesian)."""

from __future__ import annotations

SUPPORTED_LANGS: tuple[str, ...] = ("en", "id")
DEFAULT_LANG = "en"

CATALOG: dict[str, dict[str, str]] = {
    "en": {
        "menu.title": "SAM v{version}",
        "menu.header": "Quick Menu (enter number/letter, /command, or type a goal):",
        "menu.item.1": "New task (Deep)",
        "menu.item.2": "Quick ask (Fast)",
        "menu.item.3": "Task list",
        "menu.item.4": "Resume",
        "menu.item.5": "ICM memory",
        "menu.item.6": "Quota & models",
        "menu.item.7": "Backfill vectors",
        "menu.item.8": "Web dashboard",
        "menu.item.9": "Backup DB",
        "menu.item.c": "Build / Coding",
        "menu.item.0": "Exit",
        "menu.footer.build": "Build: /code <task> • /mode plan|safe|auto-edit • /undo • /verify",
        "menu.footer.other": "More: /doctor • /skills [name] • /forget <name|--all> • /ingest • /export • /show <id>",
        "prompt.deep": "Deep Goal> ",
        "prompt.fast": "Quick Ask> ",
        "prompt.memory": "Memory keyword (Enter = all)> ",
        "prompt.coding": "Coding Task ({mode} @ {dir})> ",
        "msg.goodbye": "saved. see you.",
        "msg.cancelled_back": "paused — progress kept in sqlite.",
        "msg.interrupted": "stopped — progress kept in sqlite.",
        "msg.sigint_cancelling": "pausing — keeping progress in sqlite...",
        "menu.hint": "type a goal, /menu, or /help",
        "help.title": "commands",
        "msg.force_exit": "Force exit!",
        "msg.recovered": "Recovered {count} interrupted subtask(s).",
        "msg.no_tasks": "No tasks recorded yet.",
        "msg.no_resumable": "No resumable tasks found.",
        "msg.backup_saved": "Backup saved:",
        "msg.dashboard_active": "Dashboard active:",
        "msg.ctrl_c_return": "(Ctrl+C to return to CLI)",
        "msg.ctrl_c_stop": "(Ctrl+C to stop)",
        "approval.plan_title": "Execution Approval (~{calls} calls)",
        "approval.plan_ask": "Proceed with execution?",
        "approval.action_ask": "Allow this action?",
        "approval.new_file": "New file:",
        "build.panel_title": "Build Mode",
        "build.summary_title": "Coding Summary",
        "build.no_changes": "(no file changes)",
        "build.undo_hint": "(type /undo to roll back)",
        "build.icm_saved": "Build takeaway saved to ICM (0 extra API quota).",
        "undo.empty": "No undo snapshots available.",
        "undo.title": "Rollback /undo Complete",
        "undo.restored": "Restored:",
        "undo.deleted": "New files removed:",
        "verify.missing_ws": "Workspace directory does not exist:",
        "verify.no_py": "No .py files found in {root}.",
        "verify.syntax_ok": "Syntax OK.",
        "verify.tests_ok": "Tests OK.",
        "verify.pass_summary": "{count} .py file(s) passed py_compile.",
        "verify.pass_title": "Verify PASS",
    },
    "id": {
        "menu.title": "SAM v{version}",
        "menu.header": "Menu Cepat (ketik angka/huruf, /perintah, atau langsung tujuanmu):",
        "menu.item.1": "Tugas baru (Deep)",
        "menu.item.2": "Tanya cepat (Fast)",
        "menu.item.3": "Daftar tugas",
        "menu.item.4": "Resume",
        "menu.item.5": "Memori ICM",
        "menu.item.6": "Kuota & model",
        "menu.item.7": "Backfill vector",
        "menu.item.8": "Web dashboard",
        "menu.item.9": "Backup DB",
        "menu.item.c": "Build / Coding",
        "menu.item.0": "Keluar",
        "menu.footer.build": "Build: /code <tugas> • /mode plan|safe|auto-edit • /undo • /verify",
        "menu.footer.other": "Lainnya: /doctor • /skills [nama] • /forget <nama|--all> • /ingest • /export • /show <id>",
        "prompt.deep": "Tujuan Deep> ",
        "prompt.fast": "Tanya Cepat> ",
        "prompt.memory": "Kata kunci memori (Enter = semua)> ",
        "prompt.coding": "Tugas Coding ({mode} @ {dir})> ",
        "msg.goodbye": "tersimpan. sampai nanti.",
        "msg.cancelled_back": "dijeda — progres aman di sqlite.",
        "msg.interrupted": "dihentikan — progres aman di sqlite.",
        "msg.sigint_cancelling": "menjeda — menyimpan progres ke sqlite...",
        "menu.hint": "ketik tujuan, /menu, atau /help",
        "help.title": "perintah",
        "msg.force_exit": "Force exit!",
        "msg.recovered": "Memulihkan {count} subtask yang sempat terputus.",
        "msg.no_tasks": "Belum ada tugas tercatat.",
        "msg.no_resumable": "Tidak ada tugas yang perlu dilanjutkan.",
        "msg.backup_saved": "Backup tersimpan:",
        "msg.dashboard_active": "Dashboard aktif:",
        "msg.ctrl_c_return": "(Ctrl+C kembali ke CLI)",
        "msg.ctrl_c_stop": "(Ctrl+C untuk berhenti)",
        "approval.plan_title": "Izin Eksekusi (~{calls} call)",
        "approval.plan_ask": "Lanjutkan eksekusi?",
        "approval.action_ask": "Izinkan aksi ini?",
        "approval.new_file": "File baru:",
        "build.panel_title": "Build Mode",
        "build.summary_title": "Ringkasan Coding",
        "build.no_changes": "(tidak ada perubahan file)",
        "build.undo_hint": "(ketik /undo untuk rollback)",
        "build.icm_saved": "Catatan build disimpan ke ICM (0 kuota API tambahan).",
        "undo.empty": "Tidak ada snapshot undo yang tersimpan.",
        "undo.title": "Rollback /undo Selesai",
        "undo.restored": "Dikembalikan:",
        "undo.deleted": "File baru dihapus:",
        "verify.missing_ws": "Folder workspace belum ada:",
        "verify.no_py": "Tidak ada file .py di {root}.",
        "verify.syntax_ok": "Syntax OK.",
        "verify.tests_ok": "Tests OK.",
        "verify.pass_summary": "{count} file .py lolos py_compile.",
        "verify.pass_title": "Verify PASS",
    },
}


def normalize_lang(lang: str | None) -> str:
    """Normalize a language code to 'en' or 'id', defaulting to 'en'."""
    cleaned = (lang or "").strip().lower()
    if cleaned.startswith("id"):
        return "id"
    return DEFAULT_LANG


def t(key: str, lang: str = DEFAULT_LANG, **kwargs: object) -> str:
    """Translate a catalog key for `lang` with safe fallback to English."""
    norm = normalize_lang(lang)
    template = CATALOG.get(norm, {}).get(key) or CATALOG[DEFAULT_LANG].get(key, key)
    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError):
            return template
    return template
