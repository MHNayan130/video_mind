import os
import re
import time
import threading
import subprocess
from playwright.sync_api import sync_playwright

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PROFILE_DIR = os.path.abspath(os.path.join("meeting", "chrome_profile"))
BOT_NAME = "VideoMind Notetaker"

LEAVE_BUTTON = 'button[aria-label="Leave call"]'
CAPTIONS_REGION = 'div[role="region"][aria-label="Captions"]'

bot = {"running": False, "status": "Not in a meeting", "captions": [], "thread": None}


def open_sign_in():
    subprocess.Popen([CHROME_PATH, f"--user-data-dir={PROFILE_DIR}", "https://accounts.google.com"])


def click_if_visible(page, selector: str) -> bool:
    button = page.locator(selector).first
    if button.count() > 0 and button.is_visible():
        button.click()
        return True
    return False


def join_meeting(page, url: str):
    page.goto(url)
    page.wait_for_timeout(5000)

    click_if_visible(page, 'button:has-text("Continue without microphone")')

    name_box = page.locator('input[aria-label="Your name"]')
    if name_box.count() > 0:
        name_box.fill(BOT_NAME)

    page.get_by_role("button", name=re.compile("Join now|Ask to join")).first.click(timeout=30000)


def turn_on_captions(page):
    page.wait_for_timeout(3000)
    if not click_if_visible(page, 'button[aria-label*="Turn on captions"]'):
        page.keyboard.press("c")


def read_captions(page) -> list:
    region = page.locator(CAPTIONS_REGION)
    if region.count() == 0:
        return []

    container = region.first
    while container.locator("xpath=./div").count() == 1:
        container = container.locator("xpath=./div").first

    blocks = []
    for text in container.locator("xpath=./div").all_inner_texts():
        lines = [line for line in text.split("\n") if line.strip()]
        if len(lines) > 1:
            blocks.append((lines[0], " ".join(lines[1:])))
    return blocks


def add_captions(blocks: list):
    for name, text in blocks:
        found = False
        for line in bot["captions"][-10:]:
            if line["name"] == name and line["text"][:20] == text[:20]:
                line["text"] = text
                found = True
        if not found:
            bot["captions"].append({"name": name, "text": text, "time": time.time()})


def bot_loop(url: str):
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch_persistent_context(
                PROFILE_DIR,
                channel="chrome",
                headless=False,
                no_viewport=True,
                args=["--start-maximized"],
            )
            page = browser.pages[0]

            bot["status"] = "Opening the meeting"
            join_meeting(page, url)

            bot["status"] = "Waiting for the host to let the bot in"
            page.locator(LEAVE_BUTTON).wait_for(timeout=300000)

            turn_on_captions(page)
            bot["status"] = "In the meeting"

            while bot["running"] and page.locator(LEAVE_BUTTON).count() > 0:
                add_captions(read_captions(page))
                page.wait_for_timeout(1000)

            click_if_visible(page, LEAVE_BUTTON)
            page.wait_for_timeout(1000)
            browser.close()
        bot["status"] = "Left the meeting"
    except Exception as e:
        bot["status"] = f"Error: {str(e).splitlines()[0]}"

    bot["running"] = False


def join_bot(url: str):
    bot["captions"] = []
    bot["running"] = True
    bot["status"] = "Starting browser"
    bot["thread"] = threading.Thread(target=bot_loop, args=(url,), daemon=True)
    bot["thread"].start()


def leave_bot():
    bot["running"] = False


def speaker_transcript(start: float, end: float) -> str:
    lines = [f"{line['name']}: {line['text']}" for line in bot["captions"] if start <= line["time"] <= end]
    return "\n".join(lines)
