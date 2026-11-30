import html
import os
import re
import time
import logging
from datetime import datetime, timezone, timedelta
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MSK = timezone(timedelta(hours=3))
MONTHS_RU = {
    1: "января", 2: "февраля", 3: "марта", 4: "апреля",
    5: "мая", 6: "июня", 7: "июля", 8: "августа",
    9: "сентября", 10: "октября", 11: "ноября", 12: "декабря",
}
MONTHS_NOM = {
    1: "январ", 2: "феврал", 3: "март", 4: "апрел",
    5: "ма", 6: "июн", 7: "июл", 8: "август",
    9: "сентябр", 10: "октябр", 11: "ноябр", 12: "декабр",
}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}
# openrouter/free перенесён в конец как крайний резерв
FREE_MODELS = [
    "google/gemma-4-31b-it:free",
    "qwen/qwen3.8-27b:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "openrouter/free",
]

DATE_RU_RE = re.compile(rf"\b(\d{{1,2}})\s+({'|'.join(MONTHS_RU.values())})\b", re.I)
DATE_DOT_RE = re.compile(r"\b(\d{2})\.(\d{2})(?:\.(\d{4}))?\b")
ALLOWED_TAG_RE = re.compile(r"</?(?:b|i|blockquote)>", re.I)


def fetch_soup(url: str, timeout: int = 25) -> BeautifulSoup | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        r.raise_for_status()
        if not r.encoding or r.encoding.lower() == "iso-8859-1":
            r.encoding = r.apparent_encoding or "utf-8"
        soup = BeautifulSoup(r.text, "html.parser")
        for bad in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            bad.decompose()
        logging.info("Загружено %s (%d байт)", url, len(r.text))
        return soup
    except Exception as e:
        logging.warning("Ошибка загрузки %s: %s", url, e)
        return None


def norm_date(text: str, year: int) -> str | None:
    m = DATE_DOT_RE.search(text)
    if m:
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else year
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{d:02d}.{mo:02d}.{y}"
    m = DATE_RU_RE.search(text)
    if m:
        day = int(m.group(1))
        month = next((k for k, v in MONTHS_RU.items() if v == m.group(2).lower()), None)
        if month and 1 <= day <= 31:
            return f"{day:02d}.{month:02d}.{year}"
    return None


def parse_standings() -> str:
    soup = fetch_soup("https://www.sports.ru/hockey/tournament/khl/table/")
    if not soup:
        return "Турнирная таблица недоступна."

    out = []
    for tbl in soup.find_all("table"):
        rows = [
            " | ".join(
                c for c in [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])] if c
            )[:120]
            for tr in tbl.find_all("tr")
        ]
        rows = [r for r in rows if r.count("|") >= 4]
        if len(rows) >= 6:
            label = "Западная конференция" if not out else "Восточная конференция"
            out.append(f"=== {label} ===\n" + "\n".join(rows))
    if out:
        return "\n\n".join(out[:2])

    root = soup.find("main") or soup.body or soup
    lines = [re.sub(r"\s+", " ", l).strip() for l in root.get_text("\n").splitlines() if l.strip()]
    return "\n".join(lines[:140])


def parse_protocol(url: str) -> str:
    soup = fetch_soup(url, timeout=12)
    if not soup:
        return ""
    lines = [re.sub(r"\s+", " ", l).strip() for l in soup.get_text("\n").splitlines() if l.strip()]
    keys = ("Броски в створ", "Штраф", "Вбрасывания", "Большинство", "Голы в большинстве")
    res = []
    for i, line in enumerate(lines):
        if len(line) < 35 and any(k.lower() in line.lower() for k in keys):
            prev_v = lines[i - 1] if i > 0 and len(lines[i - 1]) < 20 else ""
            next_v = lines[i + 1] if i + 1 < len(lines) and len(lines[i + 1]) < 20 else ""
            res.append(f"{prev_v} — {line} — {next_v}".strip(" —"))
    return "; ".join(dict.fromkeys(res))[:400]


def _extract_games_from_soup(soup: BeautifulSoup, target_dot: str, year: int) -> tuple[list[dict], list[str]]:
    games = []
    seen_keys = set()
    dates_seen = []

    # 1. Основной способ: построчный разбор HTML-таблиц (1 строка <tr> = 1 матч)
    for tbl in soup.find_all("table"):
        current_dt = None
        for tr in tbl.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", td.get_text(" ", strip=True))
                for td in tr.find_all(["th", "td"])
            ]
            cells = [c for c in cells if c]
            if not cells:
                continue

            row_text = " | ".join(cells)
            match_a = tr.find("a", href=re.compile(r"/hockey/match/"))
            row_dt = norm_date(cells[0], year) or (norm_date(row_text, year) if not match_a else None)

            if row_dt:
                current_dt = row_dt
                if row_dt not in dates_seen:
                    dates_seen.append(row_dt)

            if current_dt == target_dot and (match_a or len(cells) >= 3):
                # Пропускаем заголовки таблицы и чистые строки-даты
                if len(cells) == 1 and row_dt:
                    continue
                url = urljoin("https://www.sports.ru", match_a["href"]) if match_a else ""
                key = url or row_text.lower()
                if key not in seen_keys:
                    seen_keys.add(key)
                    games.append({"summary": row_text[:350], "url": url, "stats": ""})

    if games:
        return games, dates_seen

    # 2. Запасной способ: если матчи свёрстаны через <div>/<li>, а не <table>
    for a in soup.find_all("a", href=re.compile(r"/hockey/match/")):
        url = urljoin("https://www.sports.ru", a["href"])
        if url in seen_keys:
            continue
        card = a
        for _ in range(4):
            parent = card.parent
            if not parent or parent.name in ("body", "main", "section"):
                break
            txt = re.sub(r"\s+", " ", parent.get_text(" | ", strip=True))
            if 15 <= len(txt) <= 320:
                card = parent
                if norm_date(txt, year):
                    break
        card_text = re.sub(r"\s+", " ", card.get_text(" | ", strip=True))
        card_dt = norm_date(card_text, year)
        if card_dt:
            if card_dt not in dates_seen:
                dates_seen.append(card_dt)
            if card_dt == target_dot:
                seen_keys.add(url)
                games.append({"summary": card_text[:350], "url": url, "stats": ""})

    return games, dates_seen


def parse_games(target_dt: datetime, mode: str) -> list[dict]:
    target_dot = target_dt.strftime("%d.%m.%Y")
    base_url = "https://www.sports.ru/hockey/tournament/khl/calendar/"
    soup = fetch_soup(base_url)
    if not soup:
        return []

    games, dates_seen = _extract_games_from_soup(soup, target_dot, target_dt.year)

    # Если нужной даты нет на текущей странице (например, 30 ноября ищем матчи 1 декабря) — ищем ссылку на нужный месяц
    if not games and target_dot not in dates_seen:
        month_stem = MONTHS_NOM[target_dt.month]
        for a in soup.find_all("a", href=True):
            href = a["href"]
            txt = a.get_text(" ", strip=True).lower()
            if "calendar" in href and month_stem in txt:
                month_url = urljoin("https://www.sports.ru", href)
                logging.info("Переход на страницу месяца (%s): %s", txt, month_url)
                soup2 = fetch_soup(month_url)
                if soup2:
                    games, dates_seen2 = _extract_games_from_soup(soup2, target_dot, target_dt.year)
                    dates_seen = list(dict.fromkeys(dates_seen + dates_seen2))
                break

    logging.info("Даты на Sports.ru (%d шт.): %s", len(dates_seen), ", ".join(dates_seen[:15]) or "нет")
    for idx, g in enumerate(games, 1):
        logging.info("Спарсен матч %d: %s", idx, g["summary"])

    if mode == "evening":
        for g in games:
            if g["url"]:
                g["stats"] = parse_protocol(g["url"])
                time.sleep(0.4)
    return games


def ask_llm(system_p: str, user_p: str) -> str:
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    last_err = None
    for model in FREE_MODELS:
        try:
            logging.info("Запрос к модели: %s", model)
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_p}, {"role": "user", "content": user_p}],
                temperature=0.5,
                max_tokens=6000,
                extra_headers={"HTTP-Referer": "https://github.com", "X-Title": "KHL Agent"},
            )
            txt = re.sub(r"<think>.*?</think>", "", (r.choices[0].message.content or ""), flags=re.S).strip()
            if len(txt) > 100:
                logging.info("Успешный ответ от %s (%d символов)", model, len(txt))
                return txt
        except Exception as e:
            last_err = e
            logging.warning("Модель %s недоступна: %s", model, e)
            time.sleep(2)
    raise RuntimeError(f"Нет доступных моделей OpenRouter: {last_err}")


def sanitize_telegram_html(raw_text: str) -> str:
    txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", raw_text)
    txt = re.sub(r"^#{1,3}\s*(.+)$", r"<b>\1</b>", txt, flags=re.M).strip()

    # Сохраняем только разрешённые HTML-теги Telegram, остальные символы экранируем
    placeholders = []

    def _keep_tag(m: re.Match) -> str:
        placeholders.append(m.group(0).lower())
        return f"\x00TAG{len(placeholders) - 1}\x00"

    protected = ALLOWED_TAG_RE.sub(_keep_tag, txt)
    escaped = html.escape(protected, quote=False)
    for i, tag in enumerate(placeholders):
        escaped = escaped.replace(f"\x00TAG{i}\x00", tag)
    return escaped


def balance_html_chunk(chunk: str) -> str:
    stack = []
    out = []
    pos = 0
    for m in ALLOWED_TAG_RE.finditer(chunk):
        out.append(chunk[pos:m.start()])
        tag = m.group(0).lower()
        name = tag.strip("</>")
        if not tag.startswith("</"):
            stack.append(name)
            out.append(tag)
        elif name in stack:
            while stack:
                top = stack.pop()
                out.append(f"</{top}>")
                if top == name:
                    break
        pos = m.end()
    out.append(chunk[pos:])
    while stack:
        out.append(f"</{stack.pop()}>")
    return "".join(out)


def send_telegram(raw_text: str) -> None:
    token, chat_id = os.environ["TELEGRAM_TOKEN"], os.environ["CHANNEL_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    txt = sanitize_telegram_html(raw_text)

    chunks, cur = [], ""
    for para in txt.split("\n\n"):
        cand = f"{cur}\n\n{para}".strip() if cur else para
        if len(cand) <= 3800:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            cur = para[:3800]
    if cur:
        chunks.append(cur)

    for i, chunk in enumerate(chunks, 1):
        safe_chunk = balance_html_chunk(chunk)
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": safe_chunk, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20,
        )
        if not resp.ok:
            logging.warning("Telegram HTML ошибка (%s): %s", resp.status_code, resp.text)
            plain = html.unescape(re.sub(r"<[^>]+>", "", safe_chunk))
            requests.post(
                url,
                json={"chat_id": chat_id, "text": plain, "disable_web_page_preview": True},
                timeout=20,
            ).raise_for_status()
        logging.info("Опубликована часть %d/%d", i, len(chunks))
        time.sleep(1)


def resolve_mode(now: datetime) -> str:
    forced = os.getenv("RUN_MODE", "auto").strip().lower()
    if forced in ("morning", "tomorrow", "evening"):
        return forced

    trigger_cron = os.getenv("TRIGGER_CRON", "").strip()
    parts = trigger_cron.split()
    if len(parts) == 5:
        cron_hour = parts[1]
        if cron_hour in ("5", "6"):
            return "morning"
        if cron_hour in ("8", "9"):
            return "tomorrow"
        if cron_hour in ("20", "21"):
            return "evening"

    if now.hour < 6 or now.hour >= 22:
        return "evening"
    if now.hour < 11:
        return "morning"
    return "tomorrow"


def main() -> None:
    now = datetime.now(MSK)
    mode = resolve_mode(now)

    if mode == "evening":
        target_dt = now - timedelta(days=1) if now.hour < 6 else now
    elif mode == "tomorrow":
        target_dt = now + timedelta(days=1)
    else:
        target_dt = now

    date_dot = target_dt.strftime("%d.%m.%Y")
    date_label = f"{target_dt.day} {MONTHS_RU[target_dt.month]} {target_dt.year}"
    logging.info(
        "Старт агента | Сейчас: %s МСК | Режим: %s | Дата матчей: %s",
        now.strftime("%d.%m.%Y %H:%M"),
        mode,
        date_dot,
    )

    games = parse_games(target_dt, mode)
    if not games:
        logging.info("На %s матчей КХЛ не найдено. Выход.", date_dot)
        return

    logging.info("Найдено матчей: %d", len(games))
    standings = parse_standings()
    games_str = "\n".join(
        f"{i}. {g['summary']}" + (f" | Стат: {g['stats']}" if g["stats"] else "")
        for i, g in enumerate(games, 1)
    )

    sys_p = (
        "Ты грамотный российский хоккейный аналитик Telegram-канала о КХЛ. "
        "Пиши чистым, естественным русским языком без иностранных слов и канцеляризмов. "
        "СТРОГО ЗАПРЕЩЕНО выдумывать цифры, проценты большинства, статистику вратарей или факты, которых нет в переданных данных. "
        "Используй ТОЛЬКО HTML-теги Telegram: <b>, <i>, <blockquote>. Никакого Markdown (** или #). "
        "Обязательно разбери КАЖДЫЙ матч из списка."
    )

    if mode == "morning":
        usr_p = (
            f"Сделай утренний разбор матчей КХЛ на сегодня ({date_label}). Всего матчей: {len(games)}.\n"
            f"ТАБЛИЦА:\n{standings}\n\nМАТЧИ:\n{games_str}\n\n"
            f"Формат:\n🏒 <b>Игровой день КХЛ — {date_label}</b>\nПо каждому матчу: время МСК, места в таблице и очки "
            "(только из таблицы выше), <b>Плюсы и минусы команд</b>, <b>Ключ к матчу</b>.\n"
            "В конце: <blockquote>Главный матч дня и вопрос подписчикам.</blockquote>"
        )
    elif mode == "tomorrow":
        usr_p = (
            f"Сделай дневной анонс матчей КХЛ на завтра ({date_label}). Всего матчей: {len(games)}.\n"
            f"ТАБЛИЦА:\n{standings}\n\nМАТЧИ:\n{games_str}\n\n"
            f"Формат:\n📅 <b>Анонс матчей КХЛ на завтра — {date_label}</b>\nПо каждому матчу: время начала (МСК), "
            "текущие места в таблице и очки (только из таблицы выше), <b>Главная интрига</b>.\n"
            "В конце: <blockquote>Самый ожидаемый матч завтрашнего дня и вопрос подписчикам.</blockquote>"
        )
    else:
        usr_p = (
            f"Сделай ночной итог матчей КХЛ за {date_label}. Всего матчей: {len(games)}.\n"
            f"ТАБЛИЦА:\n{standings}\n\nРЕЗУЛЬТАТЫ:\n{games_str}\n\n"
            f"Формат:\n🚨 <b>Итоги игрового дня КХЛ — {date_label}</b>\nПо каждому матчу: счёт и блок "
            "<b>Разбор игры и что пошло не так</b> (причины поражения проигравшей команды, опираясь на переданные данные).\n"
            "В конце: <blockquote>Главный итог вечера.</blockquote>"
        )

    post = ask_llm(sys_p, usr_p)
    send_telegram(post)


if __name__ == "__main__":
    main()
