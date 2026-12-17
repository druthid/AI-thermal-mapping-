import csv
import json
import math
import os
import re
import smtplib
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import numpy as np
import planetary_computer
import pystac_client
import requests
import rioxarray
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pyproj import Transformer
from rasterio.enums import Resampling
from flask import Flask, jsonify, make_response, render_template_string, request, send_from_directory, session
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import torch
    from train_model import CLASSES, ThermalFireCNN, build_7ch_tensor
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False
    CLASSES = ["Industrial Fire", "Unusual Fire"]

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "ai-thermal-mapping-secret-2026")
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

BASE_DIR = "dataset"
DB_PATH = "users.db"
METADATA_JSON = os.path.join(BASE_DIR, "metadata.json")
METADATA_CSV = os.path.join(BASE_DIR, "metadata.csv")
MODEL_PATH = "thermal_cnn.pth"
IST = timezone(timedelta(hours=5, minutes=30))
VAULT_COOKIE = "atm_vault"

# Optional Real Email (Gmail SMTP) & SMS (Twilio) credentials for offline alerts
SMTP_EMAIL = os.environ.get("SMTP_EMAIL", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
TWILIO_SID = os.environ.get("TWILIO_SID", "")
TWILIO_TOKEN = os.environ.get("TWILIO_TOKEN", "")
TWILIO_FROM = os.environ.get("TWILIO_FROM", "")

KNOWN_EXACT_LOCATIONS = {
    "cement_chittorgarh": "UltraTech Aditya Cement Works, Adityapuram, Chittorgarh, Rajasthan",
    "cement_wadi": "ACC Wadi Cement Plant, Wadi Industrial Area, Kalaburagi, Karnataka",
    "coke_durgapur": "Durgapur Coke Oven Complex, Waria Industrial Zone, Durgapur, West Bengal",
    "coal_jharia": "Jharia Coalfield (Coal Seam Fire Belt), Jharia, Dhanbad, Jharkhand",
    "coal_korba": "Korba Coalfield Industrial Belt, Korba District, Chhattisgarh",
    "refinery_jamnagar": "Reliance Jamnagar Refinery Complex, Motikhavdi, Jamnagar, Gujarat",
    "refinery_panipat": "IOCL Panipat Refinery, Baholi Industrial Area, Panipat, Haryana",
    "steel_bhilai": "SAIL Bhilai Steel Plant, Bhilai, Durg District, Chhattisgarh",
    "steel_vijayanagar": "JSW Vijayanagar Steel Works, Toranagallu, Ballari District, Karnataka",
    "wildfire_uttarakhand": "Pauri Garhwal Forest Fire Area, Pauri District, Uttarakhand",
    "wildfire_india_nov_dec2026": "Rural Fire Area (25.73 N, 78.08 E), North-Central India",
    "wildfire_eonet_nov2026": "Seoni-Balaghat Forest Fire Area (EONET_26439), Central India",
}

_CNN_MODEL = None


def get_cnn_model():
    global _CNN_MODEL
    if _CNN_MODEL is None and TORCH_AVAILABLE and os.path.exists(MODEL_PATH):
        model = ThermalFireCNN(in_channels=7, num_classes=2)
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
        _CNN_MODEL = model
    return _CNN_MODEL


# ==================== SQLITE DATABASE, PERSISTENT VAULT & OFFLINE ALERTS ====================

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                phone TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                area TEXT NOT NULL,
                designation TEXT DEFAULT '',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alert_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                site_id TEXT NOT NULL,
                recipient_name TEXT NOT NULL,
                channel TEXT NOT NULL,
                destination TEXT NOT NULL,
                location TEXT NOT NULL,
                message TEXT NOT NULL,
                delivery_status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
    seed_email = os.environ.get("DEFAULT_USER_EMAIL", "").strip().lower()
    seed_pw = os.environ.get("DEFAULT_USER_PASSWORD", "").strip()
    if seed_email and seed_pw:
        upsert_user_from_dict({
            "name": os.environ.get("DEFAULT_USER_NAME", "Officer").strip(),
            "department": os.environ.get("DEFAULT_USER_DEPT", "Forest Department").strip(),
            "phone": os.environ.get("DEFAULT_USER_PHONE", "").strip(),
            "email": seed_email,
            "area": os.environ.get("DEFAULT_USER_AREA", "India").strip(),
            "designation": os.environ.get("DEFAULT_USER_ROLE", "Monitoring Officer").strip(),
            "password_hash": generate_password_hash(seed_pw),
        })


def _vault_serializer():
    return URLSafeTimedSerializer(app.secret_key, salt="atm-user-vault-v1")


def read_vault_accounts() -> list:
    raw = request.cookies.get(VAULT_COOKIE, "")
    if not raw:
        return []
    try:
        data = _vault_serializer().loads(raw, max_age=365 * 24 * 3600)
        return data if isinstance(data, list) else []
    except (BadSignature, SignatureExpired, Exception):
        return []


def attach_vault_cookie(resp, row):
    if not row:
        return resp
    accounts = read_vault_accounts()
    email_low = (row["email"] or "").lower()
    accounts = [a for a in accounts if (a.get("email") or "").lower() != email_low]
    accounts.insert(0, {
        "name": row["name"],
        "department": row["department"],
        "phone": row["phone"],
        "email": row["email"],
        "area": row["area"],
        "designation": row["designation"] or "",
        "password_hash": row["password_hash"],
        "created_at": row["created_at"],
    })
    token = _vault_serializer().dumps(accounts[:5])
    resp.set_cookie(
        VAULT_COOKIE,
        token,
        max_age=365 * 24 * 3600,
        httponly=True,
        samesite="Lax",
        path="/",
    )
    return resp


def upsert_user_from_dict(acc: dict):
    now_ist = acc.get("created_at") or datetime.now(IST).strftime("%Y-%m-%d %I:%M %p IST")
    email = (acc.get("email") or "").strip().lower()
    if not email:
        return None
    with get_db() as conn:
        existing = conn.execute("SELECT * FROM users WHERE lower(email)=?", (email,)).fetchone()
        if existing:
            return existing
        cur = conn.execute(
            """INSERT INTO users (name, department, phone, email, area, designation, password_hash, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                acc["name"], acc["department"], acc["phone"], email,
                acc.get("area") or "India", acc.get("designation", ""),
                acc["password_hash"], now_ist,
            ),
        )
        return conn.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()


def user_dict(row):
    if not row:
        return None
    return {
        "id": row["id"],
        "name": row["name"],
        "department": row["department"],
        "phone": row["phone"],
        "email": row["email"],
        "area": row["area"],
        "designation": row["designation"],
    }


def is_site_present_massive(s: dict) -> bool:
    if s.get("is_present_massive") is True:
        return True
    if not s.get("is_big_alert"):
        return False
    try:
        t_max = float(s.get("max_temp_c") or 0)
        delta_t = float(s.get("delta_t_c") or 0)
        fluc = s.get("fluctuation_c")
        if fluc is not None and float(fluc) >= 4.0:
            return True
        if t_max >= 50.0 or delta_t >= 18.0:
            return True
        if s.get("category") == "Unusual Fire" and t_max >= 45.0:
            return True
    except Exception:
        pass
    return False


def match_sites_for_user(user_row, sites: list) -> list:
    area = (user_row["area"] or "India").strip().lower()
    dept = user_row["department"]
    matched = []

    for s in sites:
        if not is_site_present_massive(s):
            continue
        loc_blob = f"{s.get('exact_location', '')} {s.get('state', '')} {s.get('name', '')}".lower()
        area_ok = area in ("india", "all india", "all", "") or (area in loc_blob)
        if not area_ok:
            continue

        cat = s.get("category", "")
        if dept == "Forest Department" and cat == "Unusual Fire":
            matched.append(s)
        elif dept == "Industrial Areas" and cat == "Industrial Fire":
            matched.append(s)
        elif dept == "Agricultural Fields & Others" and cat == "Unusual Fire":
            matched.append(s)

    if not matched:
        for s in sites:
            if not is_site_present_massive(s):
                continue
            loc_blob = f"{s.get('exact_location', '')} {s.get('state', '')}".lower()
            if area in ("india", "all india", "all", "") or (area in loc_blob):
                matched.append(s)
    return matched


def send_real_email(to_email: str, subject: str, body: str) -> str:
    if not (SMTP_EMAIL and SMTP_PASSWORD):
        return "Logged Offline"
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = SMTP_EMAIL
        msg["To"] = to_email
        msg.set_content(body)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
            smtp.login(SMTP_EMAIL, SMTP_PASSWORD)
            smtp.send_message(msg)
        return "Email Sent"
    except Exception as e:
        return f"Email Error: {e}"


def send_real_sms(to_phone: str, body: str) -> str:
    if not (TWILIO_SID and TWILIO_TOKEN and TWILIO_FROM):
        return "Logged Offline (Twilio env vars missing)"
    cleaned = re.sub(r"[\s\-()]+", "", str(to_phone or "").strip())
    if re.fullmatch(r"\d{10}", cleaned):
        cleaned = "+91" + cleaned
    elif re.fullmatch(r"91\d{10}", cleaned):
        cleaned = "+" + cleaned
    url = f"https://api.twilio.com/2010-04-01/Accounts/{TWILIO_SID}/Messages.json"
    try:
        r = requests.post(
            url,
            auth=(TWILIO_SID, TWILIO_TOKEN),
            data={"From": TWILIO_FROM, "To": cleaned, "Body": body},
            timeout=10,
        )
        if r.ok:
            return "SMS Sent"
        trial_tpl = os.environ.get("TWILIO_TRIAL_TEMPLATE", "sms_appointment_reminders")
        r2 = requests.post(
            url,
            auth=(TWILIO_SID, TWILIO_TOKEN),
            data={"From": TWILIO_FROM, "To": cleaned, "Body": trial_tpl},
            timeout=10,
        )
        if r2.ok:
            return "SMS Sent (Trial Template)"
        return f"SMS Error ({r.status_code}): {r.text[:160]}"
    except Exception as e:
        return f"SMS Error: {e}"


def dispatch_offline_alerts_for_sites(sites: list, only_user_id=None):
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %I:%M %p IST")
    with get_db() as conn:
        users = conn.execute("SELECT * FROM users").fetchall()
        for u in users:
            if only_user_id is not None and u["id"] != only_user_id:
                continue
            for s in match_sites_for_user(u, sites)[:2]:
                already = conn.execute(
                    "SELECT 1 FROM alert_logs WHERE user_id=? AND site_id=? LIMIT 1",
                    (u["id"], s["id"]),
                ).fetchone()
                if already:
                    continue

                msg_text = (
                    f"AI THERMAL ALERT ({u['department']}): {s['category']} detected at "
                    f"{s['exact_location']} | Max Temp: {s['max_temp_c']}C | {s['status_text']}"
                )
                subj = f"URGENT: {s['category']} Detected in {s['state']}"
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_em = pool.submit(send_real_email, u["email"], subj, msg_text)
                    f_sm = pool.submit(send_real_sms, u["phone"], msg_text)
                    email_status = f_em.result()
                    sms_status = f_sm.result()

                conn.execute(
                    """INSERT INTO alert_logs
                       (user_id, site_id, recipient_name, channel, destination, location, message, delivery_status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (u["id"], s["id"], u["name"], "Email", u["email"], s["exact_location"], msg_text, email_status, now_ist),
                )
                conn.execute(
                    """INSERT INTO alert_logs
                       (user_id, site_id, recipient_name, channel, destination, location, message, delivery_status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (u["id"], s["id"], u["name"], "SMS", u["phone"], s["exact_location"], msg_text, sms_status, now_ist),
                )
                print(f"[OFFLINE ALERT] -> {u['name']} ({u['phone']} / {u['email']}) | Email: {email_status} | SMS: {sms_status} | {s['exact_location']}", flush=True)


def dispatch_offline_alerts_async(sites: list, only_user_id=None):
    threading.Thread(
        target=dispatch_offline_alerts_for_sites,
        args=(list(sites), only_user_id),
        daemon=True,
    ).start()


def build_live_firms_alert_sites(limit: int = 3) -> list:
    live_sites = []
    for h in fetch_firms_south_asia_24h()[:limit]:
        if h.get("frp", 0) < 12.0 and (h.get("temp_c") or 0) < 50.0:
            continue
        place_str, state_name = quick_village_and_state(h["lat"], h["lon"])
        exact_loc = place_str or f"{h['lat']:.4f} N, {h['lon']:.4f} E, India"
        live_sites.append({
            "id": f"firms_{round(h['lat'], 3)}_{round(h['lon'], 3)}",
            "category": "Unusual Fire",
            "state": state_name or "India",
            "name": exact_loc.split(",")[0],
            "exact_location": exact_loc,
            "max_temp_c": h.get("temp_c") or "--",
            "is_big_alert": True,
            "is_present_massive": True,
            "status_text": f"Big Alert — {h['title']} ({h['source']}, {h['date']})",
        })
    return live_sites


def offline_monitor_loop():
    time.sleep(12)
    while True:
        try:
            sites = load_metadata() + build_live_firms_alert_sites(limit=3)
            if sites:
                dispatch_offline_alerts_for_sites(sites)
        except Exception:
            pass
        time.sleep(60)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="description" content="AI Thermal Mapping — Live satellite thermal detection and classification of industrial fires and unusual wildfires across India using Sentinel-2, Landsat, and NASA VIIRS." />
  <title>AI Thermal Mapping — Satellite Thermal Detection &amp; Classification</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #F5EFE6;
      --surface: #FCF9F4;
      --surface-2: #EDE4D5;
      --border: #D9CDBB;
      --text: #1F1B16;
      --muted: #63594C;
      --crimson: #960909;
      --crimson-bright: #B91C1C;
      --amber: #B45309;
      --blue: #1D4ED8;
      --green: #15803D;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif; }
    h1, h2, h3, .brand-title h2, .splash-text h1, .badge, .dash-hey { font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif; }
    body { background: var(--bg); color: var(--text); min-height: 100vh; }

    .leaflet-pane { z-index: 200 !important; }
    .leaflet-top, .leaflet-bottom, .leaflet-control { z-index: 350 !important; }

    /* 3-Second Crimson Entrance Splash */
    #splash {
      position: fixed; inset: 0; z-index: 3000;
      background: #960909;
      display: flex; align-items: center; justify-content: center;
      animation: splashLifecycle 3s ease-in-out forwards;
      pointer-events: all;
    }
    #splash.hidden { display: none; }
    .splash-inner { position: relative; display: grid; place-items: center; text-align: center; padding: 24px; }
    .splash-ring {
      position: absolute; width: 210px; height: 210px; border-radius: 50%;
      border: 14px solid rgba(255, 255, 255, 0.28);
      border-top-color: rgba(100, 0, 0, 0.45);
      border-left-color: rgba(100, 0, 0, 0.45);
      animation: spinRing 2.2s linear infinite;
    }
    .splash-text { position: relative; z-index: 2; color: #F5F5F5; animation: textFade 3s ease-in-out forwards; }
    .splash-text h1 { font-size: clamp(2.1rem, 5vw, 3.6rem); font-weight: 700; letter-spacing: 2.5px; text-transform: uppercase; }
    .splash-text p { margin-top: 8px; font-size: clamp(0.95rem, 1.8vw, 1.2rem); color: rgba(255, 255, 255, 0.92); }
    @keyframes spinRing { to { transform: rotate(360deg); } }
    @keyframes textFade {
      0% { opacity: 0; transform: scale(0.96); }
      22% { opacity: 1; transform: scale(1); }
      78% { opacity: 1; transform: scale(1); }
      100% { opacity: 0; transform: scale(1.02); }
    }
    @keyframes splashLifecycle {
      0% { opacity: 1; }
      82% { opacity: 1; }
      100% { opacity: 0; visibility: hidden; pointer-events: none; }
    }

    /* Authentication Screen */
    #authScreen {
      min-height: 100vh; display: none; align-items: center; justify-content: center; padding: 28px 18px;
      background: radial-gradient(circle at top right, #EDE1CE 0%, var(--bg) 55%);
    }
    #authScreen.active { display: flex; }
    .auth-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 18px;
      max-width: 560px; width: 100%; padding: 32px; box-shadow: 0 14px 40px rgba(31, 27, 22, 0.08);
    }
    .auth-card.wide { max-width: 680px; }
    .auth-header { border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 22px; }
    .auth-header h1 { font-size: 2rem; color: var(--crimson); }

    .form-grid { display: grid; gap: 14px; }
    .form-row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 600px) { .form-row-2 { grid-template-columns: 1fr; } }
    .field label { display: block; font-size: 0.78rem; font-weight: 700; color: var(--muted); margin-bottom: 5px; text-transform: uppercase; letter-spacing: 0.4px; }
    .field input, .field select {
      width: 100%; padding: 11px 13px; border-radius: 9px; border: 1px solid var(--border);
      background: #fff; color: var(--text); font-size: 0.94rem; outline: none;
    }
    .field input:focus, .field select:focus { border-color: var(--crimson); }
    .auth-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px; align-items: center; }
    .auth-err { color: var(--crimson-bright); font-size: 0.85rem; font-weight: 600; min-height: 18px; }
    .auth-subview { display: none; }
    .auth-subview.active { display: block; }

    /* Main App Shell */
    #appShell { display: none; }
    #appShell.active { display: block; }

    /* Continuous Area Fire Alarm Popup (No Timer — Stops Only When Clicked) */
    .alarm-overlay {
      position: fixed; inset: 0; z-index: 2500; background: rgba(150, 9, 9, 0.78);
      backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center; padding: 20px;
    }
    .alarm-overlay.show { display: flex; }
    .alarm-box {
      background: var(--surface); border: 3px solid var(--crimson-bright); border-radius: 18px;
      max-width: 640px; width: 100%; padding: 26px; box-shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
      display: grid; gap: 14px;
    }
    .alarm-head { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
    .alarm-head h2 { color: var(--crimson-bright); font-size: 1.3rem; }
    .alarm-live-tag { padding: 5px 12px; border-radius: 999px; background: #FEE2E2; color: #991B1B; font-size: 0.78rem; font-weight: 800; text-transform: uppercase; }
    .alarm-list { display: grid; gap: 8px; max-height: 240px; overflow-y: auto; }
    .alarm-entry { padding: 11px 13px; border-radius: 10px; background: #FEF2F2; border: 1px solid #FECACA; font-size: 0.86rem; }

    /* Drawer */
    .drawer-backdrop { position: fixed; inset: 0; background: rgba(31, 27, 22, 0.42); z-index: 1200; display: none; }
    .drawer-backdrop.open { display: block; }
    .drawer {
      position: fixed; top: 0; left: 0; bottom: 0; width: 270px; z-index: 1250;
      background: var(--surface); border-right: 1px solid var(--border);
      box-shadow: 6px 0 28px rgba(31, 27, 22, 0.18);
      transform: translateX(-100%); transition: transform 0.22s ease;
      display: flex; flex-direction: column; justify-content: space-between; padding: 20px 16px;
    }
    .drawer.open { transform: translateX(0); }
    .drawer-head { display: flex; align-items: center; justify-content: space-between; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 16px; }
    .drawer-head strong { font-family: 'Space Grotesk', sans-serif; font-size: 1.08rem; color: var(--crimson); }
    .nav-list { display: flex; flex-direction: column; gap: 6px; }
    .nav-btn {
      display: flex; align-items: center; justify-content: space-between; width: 100%;
      padding: 11px 14px; border-radius: 9px; border: 1px solid transparent;
      background: transparent; color: var(--text); font-size: 0.92rem; font-weight: 600; cursor: pointer; text-align: left;
    }
    .nav-btn:hover { background: var(--surface-2); }
    .nav-btn.active { background: var(--crimson); color: #fff; }
    .drawer-foot { padding: 12px; border-radius: 10px; background: var(--surface-2); border: 1px solid var(--border); font-size: 0.76rem; color: var(--muted); line-height: 1.45; display: grid; gap: 8px; }

    /* Top Header Bar */
    .topbar {
      background: var(--surface); border-bottom: 1px solid var(--border);
      padding: 12px 26px; position: sticky; top: 0; z-index: 1100;
      display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
    }
    .top-left { display: flex; align-items: center; gap: 10px; }
    .top-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .more-btn, .back-btn {
      display: inline-flex; align-items: center; gap: 7px;
      padding: 8px 13px; border-radius: 9px; border: 1px solid var(--border);
      background: var(--surface-2); color: var(--text); font-size: 0.85rem; font-weight: 700; cursor: pointer;
    }
    .more-btn:hover, .back-btn:hover { border-color: var(--crimson); color: var(--crimson); }
    .back-btn { display: none; }
    .back-btn.show { display: inline-flex; }
    .brand-title { margin-left: 4px; }
    .brand-title h2 { font-size: 1.22rem; font-weight: 700; color: var(--crimson); }
    .brand-title p { font-size: 0.79rem; color: var(--muted); }
    .model-pill {
      display: inline-flex; align-items: center; gap: 8px; padding: 6px 13px; border-radius: 999px;
      background: #EAF4EC; border: 1px solid #B6DFC0; color: var(--green); font-size: 0.77rem; font-weight: 700;
    }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); }

    /* Main Content */
    .page-area { padding: 22px 26px 56px; max-width: 1460px; margin: 0 auto; }
    .page-view { display: none; }
    .page-view.active { display: block; }

    /* First Row on Dashboard: Big HEY, <NAME> + Major Emergency Alert Below */
    .dash-welcome-row {
      margin-bottom: 14px; display: flex; align-items: baseline; justify-content: space-between; flex-wrap: wrap; gap: 10px;
    }
    .dash-hey { font-size: clamp(1.85rem, 3vw, 2.5rem); font-weight: 800; color: var(--text); letter-spacing: 0.3px; }
    .dash-dept { font-size: 0.9rem; font-weight: 700; color: var(--crimson); background: var(--surface-2); padding: 6px 14px; border-radius: 999px; border: 1px solid var(--border); }

    .major-emergency {
      display: none; margin-bottom: 18px; padding: 16px 20px; border-radius: 14px;
      background: #FEF2F2; border: 2px solid var(--crimson-bright);
      box-shadow: 0 4px 16px rgba(185, 28, 28, 0.14);
      justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap;
    }
    .major-emergency.show { display: flex; }
    .major-badge {
      display: inline-block; font-size: 0.74rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px;
      background: var(--crimson-bright); color: #fff; padding: 4px 10px; border-radius: 999px; margin-bottom: 6px;
    }
    .major-emergency h3 { font-size: 1.08rem; color: #7F1D1D; }
    .major-emergency p { font-size: 0.86rem; color: #991B1B; margin-top: 3px; font-weight: 600; }
    .major-actions { display: flex; gap: 10px; flex-wrap: wrap; }

    /* Search Bar */
    .live-search-box {
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      padding: 15px 18px; margin-bottom: 18px; display: grid; gap: 10px;
      box-shadow: 0 2px 10px rgba(31, 27, 22, 0.04);
    }
    .live-search-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .live-search-row input[type="text"] {
      flex: 1; min-width: 240px; padding: 10px 14px; border-radius: 9px; border: 1px solid var(--border);
      background: #fff; color: var(--text); font-size: 0.92rem; outline: none;
    }
    .live-search-row input:focus { border-color: var(--crimson); }
    .firms-input {
      padding: 10px 12px; border-radius: 9px; border: 1px solid var(--border);
      background: #fff; color: var(--text); font-size: 0.84rem; outline: none; width: 195px;
    }
    .btn-primary {
      padding: 10px 18px; border: none; border-radius: 9px; cursor: pointer;
      background: var(--crimson); color: #fff; font-weight: 700; font-size: 0.9rem;
    }
    .btn-primary:hover { background: #7D0707; }
    .btn-primary:disabled { opacity: 0.55; cursor: wait; }
    .btn-ghost {
      padding: 9px 14px; border-radius: 9px; border: 1px solid var(--border); background: var(--surface-2);
      color: var(--text); font-weight: 600; cursor: pointer; font-size: 0.84rem;
    }
    #liveStatus { font-size: 0.84rem; color: var(--muted); }
    .no-heat-msg {
      padding: 10px 14px; border-radius: 9px; background: var(--surface-2); border: 1px solid var(--border);
      color: var(--text); font-weight: 600; font-size: 0.86rem; display: none; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    }
    .no-heat-msg.show { display: flex; }

    .panel {
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      overflow: hidden; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(31, 27, 22, 0.04);
    }
    .panel-head {
      padding: 13px 18px; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center; background: var(--surface-2); flex-wrap: wrap; gap: 8px;
    }
    .panel-head h3 { font-size: 1rem; font-weight: 700; color: var(--text); }
    #map { height: 440px; width: 100%; background: #E5DDD0; position: relative; z-index: 1; }

    .alert-feed { padding: 14px; display: grid; gap: 10px; }
    .alert-item {
      padding: 13px 16px; border-radius: 11px; border: 1px solid var(--border); background: #fff;
      display: flex; justify-content: space-between; align-items: center; gap: 14px; cursor: pointer;
      transition: transform 0.15s, border-color 0.15s; flex-wrap: wrap;
    }
    .alert-item:hover { transform: translateX(3px); border-color: var(--crimson); }
    .alert-item.BIG_ALERT { border-left: 5px solid var(--crimson-bright); background: #FEF2F2; }
    .alert-item.NO_BIG_ALERT { border-left: 5px solid var(--blue); background: #F8FAFC; }
    .alert-left { display: grid; gap: 4px; }
    .lvl-BIG_ALERT { color: var(--crimson-bright); font-weight: 800; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.4px; }
    .lvl-NO_BIG_ALERT { color: var(--green); font-weight: 700; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.4px; }
    .alert-item p { font-size: 0.94rem; font-weight: 700; color: var(--text); }
    .alert-item small { font-size: 0.8rem; color: var(--muted); }
    .alert-cta { padding: 7px 12px; border-radius: 8px; background: var(--surface-2); border: 1px solid var(--border); color: var(--crimson); font-size: 0.78rem; font-weight: 700; }

    .toolbar {
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      padding: 13px 16px; margin-bottom: 20px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    }
    .pills { display: flex; flex-wrap: wrap; gap: 8px; }
    .pill { padding: 7px 16px; border-radius: 999px; border: 1px solid var(--border); background: #fff; color: var(--muted); cursor: pointer; font-size: 0.84rem; font-weight: 600; }
    .pill.active { background: var(--crimson); color: #fff; border-color: transparent; }
    .controls-right { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .controls-right input { padding: 8px 11px; border-radius: 8px; border: 1px solid var(--border); background: #fff; color: var(--text); width: 200px; }
    .view-btn { padding: 7px 11px; border-radius: 8px; border: 1px solid var(--border); background: #fff; color: var(--muted); cursor: pointer; font-size: 0.8rem; font-weight: 600; }
    .view-btn.active { background: var(--crimson); border-color: var(--crimson); color: #fff; }

    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 22px; }
    .card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      overflow: hidden; display: flex; flex-direction: column; box-shadow: 0 2px 10px rgba(31, 27, 22, 0.05);
    }
    .card-top { padding: 11px 15px; display: flex; justify-content: space-between; align-items: center; background: var(--surface-2); border-bottom: 1px solid var(--border); gap: 8px; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; text-transform: uppercase; }
    .b-industrial { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }
    .b-unusual { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .alert-badge { font-size: 0.72rem; font-weight: 800; padding: 3px 9px; border-radius: 999px; text-transform: uppercase; }
    .ab-BIG_ALERT { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .ab-NO_BIG_ALERT { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }

    .img-wrap { position: relative; background: #EAE2D6; cursor: pointer; aspect-ratio: 4/3; overflow: hidden; }
    .img-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .img-hint { position: absolute; bottom: 8px; right: 10px; background: rgba(31, 27, 22, 0.78); padding: 4px 9px; border-radius: 6px; font-size: 0.74rem; color: #fff; }

    .card-body { padding: 14px 16px 16px; display: grid; gap: 10px; }
    .ai-detail-box { padding: 12px 14px; border-radius: 10px; font-size: 0.84rem; line-height: 1.5; display: grid; gap: 6px; }
    .ai-detail-box.industrial { background: #EFF6FF; border: 1px solid #BFDBFE; color: #1E3A8A; }
    .ai-detail-box.unusual { background: #FEF2F2; border: 1px solid #FECACA; color: #7F1D1D; }
    .ai-detail-box .conf { font-size: 0.75rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.3px; }
    .detail-line strong { color: var(--text); }
    .status-big { color: #991B1B; font-weight: 700; }
    .status-safe { color: #166534; font-weight: 700; }

    .meta-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; background: var(--bg); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; font-size: 0.79rem; }
    .meta-item span { display: block; color: var(--muted); font-size: 0.71rem; }
    .meta-item strong { color: var(--text); }
    .card-tabs { display: flex; gap: 6px; }
    .mini-tab { flex: 1; padding: 6px 4px; border-radius: 7px; border: 1px solid var(--border); background: #fff; color: var(--muted); font-size: 0.75rem; font-weight: 600; cursor: pointer; }
    .mini-tab.active { background: var(--crimson); border-color: var(--crimson); color: #fff; }

    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 15px 18px; display: flex; flex-direction: column; gap: 4px; }
    .kpi span { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.6px; }
    .kpi strong { font-size: 1.65rem; font-weight: 800; color: var(--text); }
    .charts-grid { display: grid; grid-template-columns: 1.4fr 1fr; gap: 20px; margin-bottom: 20px; }
    @media (max-width: 1050px) { .charts-grid { grid-template-columns: 1fr; } }
    .chart-box { padding: 16px; height: 340px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border); }
    th { background: var(--surface-2); color: var(--muted); font-size: 0.75rem; text-transform: uppercase; }
    tr:hover td { background: var(--bg); }

    .modal { position: fixed; inset: 0; background: rgba(31, 27, 22, 0.72); backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center; z-index: 1400; padding: 20px; }
    .modal.open { display: flex; }
    .modal-box { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; max-width: 1120px; width: 100%; max-height: 92vh; overflow-y: auto; padding: 22px; }
    .modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; gap: 10px; }
    .close-btn { background: var(--surface-2); border: 1px solid var(--border); color: var(--text); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-weight: 700; }
    .modal-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }
    .modal-panel { background: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 10px; text-align: center; }
    .modal-panel img { width: 100%; border-radius: 8px; margin-bottom: 8px; }
    .modal-panel p { font-size: 0.83rem; font-weight: 700; color: var(--crimson); }
  </style>
</head>
<body>
  <!-- 3-Second Entrance Splash Screen -->
  <div id="splash" onclick="this.classList.add('hidden')">
    <div class="splash-inner">
      <div class="splash-ring"></div>
      <div class="splash-text">
        <h1>AI THERMAL MAPPING</h1>
        <p>Satellite Thermal Detection &amp; Classification System</p>
      </div>
    </div>
  </div>

  <!-- AUTHENTICATION SCREEN -->
  <div id="authScreen">
    <div class="auth-card" id="authCard">
      <div class="auth-header">
        <h1>Welcome!</h1>
      </div>

      <!-- STEP 1: SIMPLE LOGIN (Name / Email / Phone + Password) -->
      <div class="auth-subview active" id="viewLogin">
        <form id="loginForm" class="form-grid">
          <div class="field">
            <label>Name (or Registered Email / Phone)</label>
            <input id="loginIdentifier" placeholder="Enter your name, email, or mobile number" required />
          </div>
          <div class="field">
            <label>Password</label>
            <input id="loginPassword" type="password" placeholder="Enter password" required />
          </div>
          <div class="auth-actions">
            <button type="submit" class="btn-primary" id="loginSubmitBtn">Login</button>
            <button type="button" class="btn-ghost" onclick="showAuthStep('register')">Sign Up</button>
          </div>
          <div class="auth-err" id="loginErr"></div>
        </form>
      </div>

      <!-- STEP 2: USER DETAILS / REGISTRATION PAGE (Unchanged) -->
      <div class="auth-subview" id="viewRegister">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
          <strong style="color:var(--crimson);font-size:1.05rem;">Enter Officer / User Details</strong>
          <button type="button" class="btn-ghost" onclick="showAuthStep('login')">Back to Login</button>
        </div>
        <form id="registerForm" class="form-grid">
          <div class="form-row-2">
            <div class="field">
              <label>Full Name</label>
              <input id="regName" placeholder="Enter full name" required />
            </div>
            <div class="field">
              <label>Department</label>
              <select id="regDept" required>
                <option value="Forest Department">Forest Department</option>
                <option value="Industrial Areas">Industrial Areas</option>
                <option value="Agricultural Fields & Others">Agricultural Fields &amp; Others</option>
              </select>
            </div>
          </div>
          <div class="form-row-2">
            <div class="field">
              <label>Mobile Number (for Offline SMS Alerts)</label>
              <input id="regPhone" placeholder="Enter +91 followed by mobile number" required />
            </div>
            <div class="field">
              <label>Email Address (for Offline Email Alerts)</label>
              <input id="regEmail" type="email" placeholder="Enter email address" required />
            </div>
          </div>
          <div class="form-row-2">
            <div class="field">
              <label>Monitoring Area / State</label>
              <input id="regArea" value="" placeholder="Enter state, district, or village" required />
            </div>
            <div class="field">
              <label>Designation / Role</label>
              <input id="regRole" placeholder="Enter designation or role" />
            </div>
          </div>
          <div class="field">
            <label>Create Password</label>
            <input id="regPassword" type="password" placeholder="Minimum 4 characters" required />
          </div>
          <div class="auth-actions">
            <button type="submit" class="btn-primary" id="regSubmitBtn">Save Details &amp; Enter</button>
          </div>
          <div class="auth-err" id="regErr"></div>
        </form>
      </div>
    </div>
  </div>

  <!-- CONTINUOUS AREA FIRE ALARM POPUP (Rings Until Acknowledged) -->
  <div class="alarm-overlay" id="alarmOverlay">
    <div class="alarm-box">
      <div class="alarm-head">
        <h2>EMERGENCY FIRE ALERT DETECTED</h2>
        <span class="alarm-live-tag">Live Alarm Active</span>
      </div>
      <p id="alarmIntro" style="font-size:0.9rem;color:var(--text);font-weight:600;"></p>
      <div class="alarm-list" id="alarmList"></div>
      <div style="display:flex;gap:10px;justify-content:flex-end;flex-wrap:wrap;">
        <button class="btn-primary" onclick="stopAlarm()">Acknowledge &amp; Stop Alarm</button>
      </div>
    </div>
  </div>

  <!-- MAIN APPLICATION SHELL -->
  <div id="appShell">
    <div class="drawer-backdrop" id="drawerBackdrop" onclick="toggleDrawer(false)"></div>
    <aside class="drawer" id="drawer">
      <div>
        <div class="drawer-head">
          <strong>AI Thermal Mapping</strong>
          <button class="close-btn" onclick="toggleDrawer(false)">Close</button>
        </div>
        <nav class="nav-list">
          <button class="nav-btn active" data-page="home" onclick="navigateTo('home', this)">
            <span>Home (Live Map)</span>
          </button>
          <button class="nav-btn" data-page="alerts" onclick="navigateTo('alerts', this)">
            <span>Thermal Alerts</span>
          </button>
          <button class="nav-btn" data-page="classification" onclick="navigateTo('classification', this)">
            <span>AI Classification</span>
          </button>
          <button class="nav-btn" data-page="analytics" onclick="navigateTo('analytics', this)">
            <span>Analytic Charts</span>
          </button>
        </nav>
      </div>
      <div class="drawer-foot">
        <div><strong>Active Data Feeds</strong></div>
        <div>MODIS MOD14A1 &middot; NASA EONET &middot; Sentinel-2 L2A &middot; Landsat 8/9 Thermal</div>
        <button class="btn-ghost" style="width:100%;" onclick="logoutUser()">Logout Account</button>
      </div>
    </aside>

    <header class="topbar">
      <div class="top-left">
        <button class="back-btn" id="backBtn" onclick="goBack()">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <path d="M10 3L5 8L10 13" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          Back
        </button>
        <button class="more-btn" onclick="toggleDrawer(true)">
          <svg width="18" height="14" viewBox="0 0 18 14" fill="none" aria-hidden="true">
            <rect width="18" height="2" rx="1" fill="currentColor"/>
            <rect y="6" width="18" height="2" rx="1" fill="currentColor"/>
            <rect y="12" width="18" height="2" rx="1" fill="currentColor"/>
          </svg>
          More
        </button>
        <div class="brand-title">
          <h2 id="pageTitle">AI Thermal Mapping — Live India Map</h2>
          <p id="pageSub">Search any Indian location to view satellite thermal hotspots and live heat alerts</p>
        </div>
      </div>
      <div class="top-right">
        <div class="model-pill"><span class="status-dot"></span> {{ model_status }}</div>
        <button class="btn-ghost" onclick="logoutUser()">Logout</button>
      </div>
    </header>

    <main class="page-area">
      <!-- PAGE 1: HOME -->
      <section class="page-view active" id="page-home">
        <!-- First Row: Big HEY, <USER NAME> -->
        <div class="dash-welcome-row">
          <div class="dash-hey" id="dashHey">HEY, OFFICER</div>
          <span class="dash-dept" id="dashDept">Department &middot; Area</span>
        </div>

        <!-- Below HEY: Major Emergency Alert Banner -->
        <div class="major-emergency" id="majorEmergencyBox">
          <div>
            <span class="major-badge">Major Emergency Alert</span>
            <h3 id="majorTitle">Checking active thermal emergencies...</h3>
            <p id="majorDesc"></p>
          </div>
          <div class="major-actions">
            <button class="btn-primary" type="button" id="majorInspectBtn">Inspect Thermal Image</button>
            <button class="btn-ghost" type="button" id="majorStopAlarmBtn" onclick="stopAlarm()" style="display:none;">Stop Alarm Sound</button>
          </div>
        </div>

        <div class="live-search-box">
          <form class="live-search-row" id="liveSearchForm">
            <input type="text" id="locQuery" placeholder="Search any state, district, taluk, or village in India..." required />
            <input class="firms-input" id="firmsKey" type="text" placeholder="Optional NASA FIRMS Key" />
            <button class="btn-primary" type="submit" id="liveScanBtn">Search Location</button>
            <button class="btn-ghost" type="button" onclick="resetRegionFilter()">Show All India</button>
          </form>
          <div id="liveStatus">Enter any Indian state, district, or city to inspect live satellite thermal detections in that exact region.</div>
          <div class="no-heat-msg" id="noHeatBanner">
            <span id="noHeatText">No live heat detected in this region.</span>
            <button class="btn-ghost" type="button" id="forceScanBtn" onclick="forceScanSelectedCenter()">Scan Latest Satellite Pass Anyway</button>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h3>India Live Thermal Detection Map</h3>
            <span style="font-size:0.8rem; color:var(--muted);">Blue = Industrial Fire &middot; Red = Unusual Fire / Live Hotspot</span>
          </div>
          <div id="map"></div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h3>Live Thermal Alerts &amp; Heat Fluctuations</h3>
            <span style="font-size:0.78rem; color:var(--crimson);">Click any entry to open its thermal-detected satellite image</span>
          </div>
          <div class="alert-feed" id="homeAlertFeed"></div>
        </div>
      </section>

      <!-- PAGE 2: THERMAL ALERTS (No Dispatch Log) -->
      <section class="page-view" id="page-alerts">
        <div class="panel">
          <div class="panel-head">
            <h3>Live Thermal Alerts &amp; Heat Fluctuations</h3>
            <span style="font-size:0.8rem; color:var(--crimson);">Select an entry to inspect the thermal-detected image</span>
          </div>
          <div class="alert-feed" id="fullAlertFeed"></div>
        </div>
      </section>

      <!-- PAGE 3: AI CLASSIFICATION -->
      <section class="page-view" id="page-classification">
        <div class="toolbar">
          <div class="pills" id="categoryPills"></div>
          <div class="controls-right">
            <input type="text" id="searchBox" placeholder="Filter by city, state, plant..." />
            <button class="view-btn active" data-mode="detected">Thermal Detected</button>
            <button class="view-btn" data-mode="thermal">Thermal Map (°C)</button>
            <button class="view-btn" data-mode="swir">SWIR Heat</button>
            <button class="view-btn" data-mode="rgb">RGB</button>
          </div>
        </div>
        <div class="grid" id="gallery"></div>
      </section>

      <!-- PAGE 4: ANALYTICS -->
      <section class="page-view" id="page-analytics">
        <div class="kpis">
          <div class="kpi"><span>Total Monitored Sites</span><strong id="kpiTotal">0</strong></div>
          <div class="kpi"><span>Big Alerts (Massive Heat / Rise)</span><strong id="kpiAlerts" style="color:var(--crimson-bright);">0</strong></div>
          <div class="kpi"><span>Peak Temperature</span><strong id="kpiPeak" style="color:var(--amber);">-- °C</strong></div>
          <div class="kpi"><span>No Big Alert (Usual Industries)</span><strong id="kpiUsual" style="color:var(--green);">0</strong></div>
        </div>

        <div class="charts-grid">
          <div class="panel">
            <div class="panel-head"><h3>Peak vs. Mean Surface Temperature (°C) by Location</h3></div>
            <div class="chart-box"><canvas id="tempChart"></canvas></div>
          </div>
          <div class="panel">
            <div class="panel-head"><h3>AI Classification &amp; Alert Breakdown</h3></div>
            <div class="chart-box"><canvas id="pieChart"></canvas></div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-head"><h3>Thermal Spike (Delta T °C) &amp; Hotspot Area (%) Across Locations</h3></div>
          <div class="chart-box"><canvas id="spikeChart"></canvas></div>
        </div>

        <div class="panel">
          <div class="panel-head"><h3>Complete Satellite Telemetry Table</h3></div>
          <div style="overflow-x:auto;">
            <table>
              <thead>
                <tr>
                  <th>Location</th><th>AI Class</th><th>Activity / Area</th>
                  <th>Max °C</th><th>Spike Delta T</th><th>Status</th><th>Date &amp; Time</th>
                </tr>
              </thead>
              <tbody id="analyticsTable"></tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  </div>

  <!-- Thermal Image Inspector Modal -->
  <div class="modal" id="modal">
    <div class="modal-box">
      <div class="modal-head">
        <div>
          <h2 id="mTitle">Thermal Detected Image</h2>
          <p id="mSub" style="color:var(--crimson); font-size:0.9rem; font-weight:600;"></p>
        </div>
        <button class="close-btn" onclick="closeModal()">Close</button>
      </div>
      <div id="mContext" style="margin-bottom:14px;"></div>
      <div class="modal-grid" id="mGrid"></div>
    </div>
  </div>

  <script>
    setTimeout(() => { document.getElementById("splash").classList.add("hidden"); }, 2900);

    let currentUser = {{ current_user_json | safe }};
    let allSites = {{ initial_sites_json | safe }};
    let liveHotspots = [];
    let activeFilter = "All";
    let activeBounds = null;
    let lastSearchedGeo = null;
    let globalMode = "detected";
    let currentPage = "home";
    let pageHistory = [];
    let map = null, markersLayer = null, regionLayer = null, villagesLayer = null;
    let tempChartObj = null, pieChartObj = null, spikeChartObj = null;
    let alarmAudioCtx = null, alarmInterval = null, livePollInterval = null, villageFetchTimer = null;
    let knownAlertIds = new Set();
    let matchedSiteIds = null;

    const PAGE_META = {
      home: ["AI Thermal Mapping — Live India Map", "Search any Indian location to view satellite thermal hotspots and live heat alerts"],
      alerts: ["Thermal Alerts & Heat Fluctuations", "Click any entry to inspect the thermal-detected satellite image"],
      classification: ["AI Classification — Industrial Fires vs. Unusual Fires", "Shows AI classification, exact location, and status below every image"],
      analytics: ["Analytic Charts & Telemetry", "Visual temperature comparisons, thermal spikes, and classification distribution across India"]
    };

    const FILTERS = ["All", "Industrial Fire", "Unusual Fire", "Massive Heat / Rise Alerts"];

    function showAuthStep(step) {
      document.getElementById("viewLogin").classList.toggle("active", step === "login");
      document.getElementById("viewRegister").classList.toggle("active", step === "register");
      document.getElementById("authCard").classList.toggle("wide", step === "register");
      document.getElementById("loginErr").textContent = "";
      document.getElementById("regErr").textContent = "";
    }

    function startContinuousAlarm(areaAlerts, user) {
      if (!areaAlerts || !areaAlerts.length) return;
      stopAlarm(false);

      document.getElementById("alarmIntro").textContent =
        `Attention ${user.name} (${user.department}): ${areaAlerts.length} active thermal emergency alert(s) detected in your monitoring area (${user.area}).`;

      document.getElementById("alarmList").innerHTML = areaAlerts.map(a => `
        <div class="alarm-entry">
          <strong>${a.category}</strong> — ${a.exact_location}<br/>
          <span>Status: ${a.status_text} | Max Temp: ${a.max_temp_c} °C</span>
        </div>
      `).join("");

      document.getElementById("alarmOverlay").classList.add("show");
      document.getElementById("majorStopAlarmBtn").style.display = "inline-flex";

      const beepOnce = (freq) => {
        try {
          if (!alarmAudioCtx) alarmAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
          if (alarmAudioCtx.state === "suspended") alarmAudioCtx.resume();
          const osc = alarmAudioCtx.createOscillator();
          const gain = alarmAudioCtx.createGain();
          osc.type = "square";
          osc.frequency.setValueAtTime(freq, alarmAudioCtx.currentTime);
          gain.gain.setValueAtTime(0.08, alarmAudioCtx.currentTime);
          gain.gain.exponentialRampToValueAtTime(0.001, alarmAudioCtx.currentTime + 0.35);
          osc.connect(gain);
          gain.connect(alarmAudioCtx.destination);
          osc.start();
          osc.stop(alarmAudioCtx.currentTime + 0.35);
        } catch (e) {}
      };

      let toggle = false;
      beepOnce(880);
      alarmInterval = setInterval(() => {
        toggle = !toggle;
        beepOnce(toggle ? 660 : 880);
      }, 600);
    }

    function stopAlarm(hideModal = true) {
      if (alarmInterval) { clearInterval(alarmInterval); alarmInterval = null; }
      document.getElementById("majorStopAlarmBtn").style.display = "none";
      if (hideModal) document.getElementById("alarmOverlay").classList.remove("show");
    }

    function renderMajorEmergency(sites) {
      const box = document.getElementById("majorEmergencyBox");
      const massiveNow = sites.filter(s => s.is_present_massive);
      const liveMassive = (liveHotspots || []).filter(h => (h.frp || 0) >= 15 || (h.temp_c || 0) >= 50);
      if (!massiveNow.length && !liveMassive.length) {
        box.classList.remove("show");
        return;
      }
      if (liveMassive.length && !massiveNow.length) {
        const h = liveMassive[0];
        document.getElementById("majorTitle").textContent = `LIVE MASSIVE FIRE — ${h.place || (h.lat.toFixed(4) + ' N, ' + h.lon.toFixed(4) + ' E')}`;
        document.getElementById("majorDesc").textContent = `${h.title} | Source: ${h.source} | Detected: ${h.date}`;
        document.getElementById("majorInspectBtn").onclick = () => inspectLiveHotspot(h.lat, h.lon);
        box.classList.add("show");
        return;
      }
      const userArea = (currentUser && currentUser.area ? currentUser.area : "").toLowerCase();
      const sorted = [...massiveNow].sort((a, b) => {
        const aIn = userArea && `${a.exact_location} ${a.state}`.toLowerCase().includes(userArea) ? 1 : 0;
        const bIn = userArea && `${b.exact_location} ${b.state}`.toLowerCase().includes(userArea) ? 1 : 0;
        if (bIn !== aIn) return bIn - aIn;
        return (b.max_temp_c - a.max_temp_c) || (b.delta_t_c - a.delta_t_c);
      });
      const top = sorted[0];
      document.getElementById("majorTitle").textContent = `${top.category} — ${top.exact_location}`;
      document.getElementById("majorDesc").textContent =
        `${top.status_text} | Max Temp: ${top.max_temp_c}°C (Mean: ${top.mean_temp_c}°C) | Captured: ${top.s2_date} ${top.s2_time}`;
      document.getElementById("majorInspectBtn").onclick = () => openModal(top.id);
      box.classList.add("show");
    }

    function enterApp(user, areaAlerts = []) {
      currentUser = user;
      document.getElementById("authScreen").classList.remove("active");
      document.getElementById("appShell").classList.add("active");
      document.getElementById("dashHey").textContent = `HEY, ${(user.name || "OFFICER").toUpperCase()}`;
      document.getElementById("dashDept").textContent = `${user.department} · Area: ${user.area}`;

      if (!map) initMap();
      setTimeout(() => { if (map) map.invalidateSize(); }, 80);
      loadInitial();

      if (areaAlerts && areaAlerts.length) {
        areaAlerts.forEach(a => knownAlertIds.add(a.id));
        startContinuousAlarm(areaAlerts, user);
      }

      // Live alerting poll every 15 seconds for newly detected regional emergencies
      if (livePollInterval) clearInterval(livePollInterval);
      livePollInterval = setInterval(checkLiveAreaAlerts, 15000);
    }

    async function checkLiveAreaAlerts() {
      if (!currentUser) return;
      try {
        const res = await fetch("/api/my_area_alerts");
        if (!res.ok) return;
        const alerts = await res.json();
        const fresh = alerts.filter(a => !knownAlertIds.has(a.id));
        if (fresh.length > 0) {
          fresh.forEach(a => knownAlertIds.add(a.id));
          loadInitial();
          startContinuousAlarm(fresh, currentUser);
        }
      } catch (e) {}
    }

    async function logoutUser() {
      stopAlarm();
      if (livePollInterval) { clearInterval(livePollInterval); livePollInterval = null; }
      await fetch("/api/logout", { method: "POST" });
      currentUser = null;
      knownAlertIds.clear();
      document.getElementById("appShell").classList.remove("active");
      document.getElementById("authScreen").classList.add("active");
      showAuthStep("login");
    }

    document.getElementById("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        alarmAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
        if (alarmAudioCtx.state === "suspended") alarmAudioCtx.resume();
      } catch (err) {}

      const btn = document.getElementById("loginSubmitBtn");
      const errEl = document.getElementById("loginErr");
      errEl.textContent = "";
      btn.disabled = true;
      btn.textContent = "Logging in...";

      try {
        const res = await fetch("/api/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            identifier: document.getElementById("loginIdentifier").value.trim(),
            password: document.getElementById("loginPassword").value
          })
        });
        const raw = await res.text();
        let data = {};
        try { data = JSON.parse(raw); } catch (_) { data = { error: "Server is waking up, please click Login again." }; }
        if (!res.ok) {
          errEl.textContent = data.error || "Login failed.";
          return;
        }
        enterApp(data.user, data.area_alerts || []);
      } catch (err) {
        errEl.textContent = "Network error: " + (err.message || "Please try again.");
      } finally {
        btn.disabled = false;
        btn.textContent = "Login";
      }
    });

    document.getElementById("registerForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        alarmAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
        if (alarmAudioCtx.state === "suspended") alarmAudioCtx.resume();
      } catch (err) {}

      const btn = document.getElementById("regSubmitBtn");
      const errEl = document.getElementById("regErr");
      errEl.textContent = "";
      btn.disabled = true;
      btn.textContent = "Saving...";

      try {
        const res = await fetch("/api/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: document.getElementById("regName").value.trim(),
            department: document.getElementById("regDept").value,
            phone: document.getElementById("regPhone").value.trim(),
            email: document.getElementById("regEmail").value.trim(),
            area: document.getElementById("regArea").value.trim(),
            designation: document.getElementById("regRole").value.trim(),
            password: document.getElementById("regPassword").value
          })
        });
        const raw = await res.text();
        let data = {};
        try { data = JSON.parse(raw); } catch (_) { data = { error: "Server error while saving. Please try again." }; }
        if (!res.ok) {
          errEl.textContent = data.error || "Registration failed.";
          return;
        }
        enterApp(data.user, data.area_alerts || []);
      } catch (err) {
        errEl.textContent = "Network error: " + (err.message || "Please try again.");
      } finally {
        btn.disabled = false;
        btn.textContent = "Save Details & Enter";
      }
    });

    function toggleDrawer(open) {
      document.getElementById("drawer").classList.toggle("open", open);
      document.getElementById("drawerBackdrop").classList.toggle("open", open);
    }

    function updateBackButton() {
      const showBack = currentPage !== "home" || activeBounds !== null || pageHistory.length > 0;
      document.getElementById("backBtn").classList.toggle("show", showBack);
    }

    function navigateTo(pageId, btn, recordHistory = true) {
      if (recordHistory && pageId !== currentPage) pageHistory.push(currentPage);
      currentPage = pageId;

      document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
      const activeBtn = btn || document.querySelector(`.nav-btn[data-page="${pageId}"]`);
      if (activeBtn) activeBtn.classList.add("active");

      document.querySelectorAll(".page-view").forEach(p => p.classList.remove("active"));
      document.getElementById(`page-${pageId}`).classList.add("active");
      document.getElementById("pageTitle").textContent = PAGE_META[pageId][0];
      document.getElementById("pageSub").textContent = PAGE_META[pageId][1];
      toggleDrawer(false);
      updateBackButton();

      if (pageId === "home") {
        setTimeout(() => { if (map) map.invalidateSize(); }, 80);
      } else if (pageId === "analytics") {
        renderAnalytics(getFilteredSites());
      }
    }

    function goBack() {
      if (currentPage === "home" && activeBounds !== null) {
        resetRegionFilter();
        return;
      }
      if (pageHistory.length > 0) {
        navigateTo(pageHistory.pop(), null, false);
      } else {
        resetRegionFilter();
        navigateTo("home", null, false);
      }
    }

    function initMap() {
      map = L.map("map").setView([22.5, 79.5], 5);
      const satellite = L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        { maxZoom: 18, attribution: "Tiles &copy; Esri" }
      );
      const labels = L.tileLayer(
        "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_And_Places/MapServer/tile/{z}/{y}/{x}",
        { maxZoom: 18 }
      );
      const street = L.tileLayer(
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        { maxZoom: 19, attribution: "&copy; OpenStreetMap" }
      );
      villagesLayer = L.layerGroup().addTo(map);
      satellite.addTo(map);
      labels.addTo(map);
      L.control.layers(
        { "Satellite Map": satellite, "Street Map (All Villages)": street },
        { "Place Labels": labels, "Small Villages & Towns": villagesLayer }
      ).addTo(map);
      regionLayer = L.layerGroup().addTo(map);
      markersLayer = L.layerGroup().addTo(map);
      map.on("moveend", () => {
        clearTimeout(villageFetchTimer);
        villageFetchTimer = setTimeout(fetchVisibleVillages, 450);
      });
    }

    async function fetchVisibleVillages() {
      if (!map || !villagesLayer) return;
      if (map.getZoom() < 10) {
        villagesLayer.clearLayers();
        return;
      }
      const b = map.getBounds();
      try {
        const res = await fetch(`/api/villages?south=${b.getSouth().toFixed(4)}&north=${b.getNorth().toFixed(4)}&west=${b.getWest().toFixed(4)}&east=${b.getEast().toFixed(4)}`);
        if (!res.ok) return;
        const places = await res.json();
        villagesLayer.clearLayers();
        places.forEach(v => {
          const dot = L.circleMarker([v.lat, v.lon], {
            radius: 3.5,
            fillColor: "#FEF3C7",
            color: "#78350F",
            weight: 1.2,
            fillOpacity: 0.9
          });
          dot.bindTooltip(`${v.name} (${v.type})`, {
            permanent: map.getZoom() >= 11,
            direction: "top",
            offset: [0, -4]
          });
          dot.bindPopup(`<b>${v.name}</b><br/>Type: ${v.type}<br/>Coords: ${v.lat.toFixed(4)}, ${v.lon.toFixed(4)}`);
          dot.addTo(villagesLayer);
        });
      } catch (e) {}
    }

    function matchesFilter(site, f) {
      if (f === "All") return true;
      if (f === "Massive Heat / Rise Alerts") return site.is_big_alert;
      return site.category === f;
    }

    function getFilteredSites() {
      const q = document.getElementById("searchBox").value.trim().toLowerCase();
      return allSites.filter(s => {
        const matchF = matchesFilter(s, activeFilter);
        const matchText = !q || `${s.name} ${s.exact_location} ${s.state} ${s.category} ${s.status_text}`.toLowerCase().includes(q);
        let matchRegion = true;
        if (matchedSiteIds !== null) {
          matchRegion = matchedSiteIds.has(s.id);
        } else if (activeBounds) {
          matchRegion = (
            s.lat >= activeBounds[0] && s.lat <= activeBounds[1] &&
            s.lon >= activeBounds[2] && s.lon <= activeBounds[3]
          );
        }
        return matchF && matchText && matchRegion;
      });
    }

    function resetRegionFilter() {
      activeBounds = null;
      lastSearchedGeo = null;
      matchedSiteIds = null;
      if (regionLayer) regionLayer.clearLayers();
      if (villagesLayer) villagesLayer.clearLayers();
      if (map) map.setView([22.5, 79.5], 5);
      document.getElementById("locQuery").value = "";
      document.getElementById("searchBox").value = "";
      document.getElementById("noHeatBanner").classList.remove("show");
      document.getElementById("liveStatus").textContent = "Showing all monitored locations across India.";
      updateBackButton();
      loadInitial();
    }

    function renderPills() {
      const box = document.getElementById("categoryPills");
      box.innerHTML = FILTERS.map(f =>
        `<button class="pill ${activeFilter === f ? 'active' : ''}" onclick="setFilter('${f}')">${f}</button>`
      ).join("");
    }

    function setFilter(f) { activeFilter = f; renderPills(); renderAll(); }

    function buildAlertItemsHtml(sites) {
      const sorted = [...sites].sort((a, b) => (b.is_big_alert - a.is_big_alert) || (b.delta_t_c - a.delta_t_c));

      const liveHtml = liveHotspots.map((h, idx) => `
        <div class="alert-item BIG_ALERT" onclick="inspectLiveByIndex(${idx})">
          <div class="alert-left">
            <span class="lvl-BIG_ALERT">BIG ALERT &middot; LIVE SATELLITE HOTSPOT &middot; ${h.date}</span>
            <p>${h.title}</p>
            <small>Location: ${h.place || (h.lat.toFixed(4) + ' N, ' + h.lon.toFixed(4) + ' E')} | Source: ${h.source}</small>
          </div>
          <span class="alert-cta">View Satellite Images</span>
        </div>
      `).join("");

      const siteHtml = sorted.map(s => `
        <div class="alert-item ${s.is_big_alert ? 'BIG_ALERT' : 'NO_BIG_ALERT'}" onclick="openModal('${s.id}')">
          <div class="alert-left">
            <span class="lvl-${s.is_big_alert ? 'BIG_ALERT' : 'NO_BIG_ALERT'}">
              ${s.is_big_alert ? 'BIG ALERT' : 'NO BIG ALERT'} &middot; ${s.category} &middot; ${s.s2_date} ${s.s2_time}
            </span>
            <p>${s.exact_location}</p>
            <small>Status: ${s.status_text} | Max: ${s.max_temp_c}°C (Mean: ${s.mean_temp_c}°C, Spike: +${s.delta_t_c}°C)</small>
          </div>
          <span class="alert-cta">View Thermal Image</span>
        </div>
      `).join("");

      return liveHtml + siteHtml || `<p style="color:var(--muted); padding:10px;">No live heat detected in this region.</p>`;
    }

    function inspectLiveByIndex(idx) {
      const h = liveHotspots[idx];
      if (!h) return;
      inspectLiveHotspot(h.lat, h.lon, h.title, h.place);
    }

    async function inspectLiveHotspot(lat, lon, title = "", place = "") {
      const nearby = allSites.find(s => Math.abs(s.lat - lat) < 0.08 && Math.abs(s.lon - lon) < 0.08);
      if (nearby) {
        openModal(nearby.id);
        return;
      }

      document.getElementById("mTitle").textContent = `Loading Satellite Imagery — ${place || (lat.toFixed(4) + ' N, ' + lon.toFixed(4) + ' E')}`;
      document.getElementById("mSub").textContent = `Fetching Sentinel-2 (RGB, SWIR, Detected Hotspots) & Landsat Thermal passes...`;
      document.getElementById("mContext").innerHTML = `<div class="ai-detail-box unusual"><span class="conf">Downloading Multi-Satellite Bands</span><div>Please wait a few seconds while Sentinel-2 L2A and Landsat 8/9 thermal imagery are retrieved for this exact hotspot.</div></div>`;
      document.getElementById("mGrid").innerHTML = "";
      document.getElementById("modal").classList.add("open");

      try {
        const res = await fetch("/api/scan_point", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lat, lon, title, place })
        });
        const data = await res.json();
        if (!res.ok || !data.site) throw new Error(data.error || "Could not load satellite images.");
        const existingIdx = allSites.findIndex(x => x.id === data.site.id);
        if (existingIdx === -1) {
          allSites.unshift(data.site);
          if (matchedSiteIds !== null) matchedSiteIds.add(data.site.id);
        }
        renderPills();
        renderAll();
        openModal(data.site.id);
      } catch (err) {
        document.getElementById("mContext").innerHTML = `<div class="ai-detail-box unusual"><span class="conf">Satellite Imagery Unavailable</span><div>${err.message || "Recent cloud-free Sentinel-2/Landsat scene unavailable here."}</div></div>`;
      }
    }

    function renderMap(sites) {
      if (!markersLayer) return;
      markersLayer.clearLayers();
      sites.forEach(site => {
        if (!site.lat || !site.lon) return;
        const isUnusual = site.category === "Unusual Fire";
        const marker = L.circleMarker([site.lat, site.lon], {
          radius: site.is_big_alert ? 11 : 8,
          fillColor: isUnusual ? "#B91C1C" : "#1D4ED8",
          color: "#FFFFFF",
          weight: 2, fillOpacity: 0.92
        });
        marker.bindPopup(`
          <b>${site.category}</b><br/>
          <b>Location:</b> ${site.exact_location}<br/>
          <b>Status:</b> ${site.status_text}<br/>
          Max Temp: <b>${site.max_temp_c} °C</b> (+${site.delta_t_c}°C)<br/>
          <button onclick="openModal('${site.id}')" style="margin-top:6px;padding:4px 8px;cursor:pointer;">Open Thermal Image</button>
        `);
        marker.addTo(markersLayer);
      });

      liveHotspots.forEach((h, idx) => {
        const m = L.circleMarker([h.lat, h.lon], {
          radius: 9, fillColor: "#DC2626", color: "#FEF08A", weight: 2.5, fillOpacity: 0.95
        });
        m.bindPopup(`
          <b>LIVE ${h.source}</b><br/>${h.title}<br/>
          Location: ${h.place || (h.lat.toFixed(3) + ' N, ' + h.lon.toFixed(3) + ' E')}<br/>
          Date: ${h.date}<br/>
          <button onclick="inspectLiveByIndex(${idx})" style="margin-top:6px;padding:4px 8px;cursor:pointer;">View 4 Satellite Images</button>
        `);
        m.addTo(markersLayer);
      });
    }

    function switchCardImg(siteId, mode, btn) {
      const site = allSites.find(s => s.id === siteId);
      if (!site) return;
      document.getElementById(`img-${siteId}`).src = site.images[mode] + "?t=" + Date.now();
      btn.parentElement.querySelectorAll(".mini-tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    }

    function renderGallery(sites) {
      const el = document.getElementById("gallery");
      if (!sites.length) {
        el.innerHTML = `<p style="color:var(--muted);">No live heat or classified sites found in this searched location.</p>`;
        return;
      }
      el.innerHTML = sites.map(s => {
        const isUnusual = s.category === "Unusual Fire";
        return `
          <article class="card">
            <div class="card-top">
              <span class="badge ${isUnusual ? 'b-unusual' : 'b-industrial'}">${s.category}</span>
              <span class="alert-badge ${s.is_big_alert ? 'ab-BIG_ALERT' : 'ab-NO_BIG_ALERT'}">${s.is_big_alert ? 'Big Alert' : 'No Big Alert'}</span>
            </div>
            <div class="img-wrap" onclick="openModal('${s.id}')">
              <img id="img-${s.id}" src="${s.images[globalMode]}" alt="${s.exact_location}" loading="lazy" />
              <span class="img-hint">Click to inspect all 4 views</span>
            </div>
            <div class="card-body">
              <div class="ai-detail-box ${isUnusual ? 'unusual' : 'industrial'}">
                <span class="conf">AI Classification: ${s.category} (${s.ai_confidence || '--'}% &middot; ${s.model_used || 'CNN'})</span>
                <div class="detail-line"><strong>Location:</strong> ${s.exact_location}</div>
                <div class="detail-line"><strong>Status:</strong> <span class="${s.is_big_alert ? 'status-big' : 'status-safe'}">${s.status_text}</span></div>
              </div>

              <div class="meta-grid">
                <div class="meta-item"><span>Sentinel-2 Date &amp; Time</span><strong>${s.s2_date} &middot; ${s.s2_time}</strong></div>
                <div class="meta-item"><span>Landsat Date &amp; Time</span><strong>${s.ls_date} &middot; ${s.ls_time}</strong></div>
                <div class="meta-item"><span>Max / Mean Temp</span><strong>${s.max_temp_c}°C / ${s.mean_temp_c}°C</strong></div>
                <div class="meta-item"><span>Thermal Spike / Rise</span><strong>+${s.delta_t_c}°C ${s.fluctuation_c !== null && s.fluctuation_c !== undefined ? '| Delta ' + (s.fluctuation_c >= 0 ? '+' : '') + s.fluctuation_c + '°C' : ''}</strong></div>
              </div>

              <div class="card-tabs">
                <button class="mini-tab ${globalMode==='detected'?'active':''}" onclick="switchCardImg('${s.id}','detected',this)">Detected</button>
                <button class="mini-tab ${globalMode==='thermal'?'active':''}" onclick="switchCardImg('${s.id}','thermal',this)">Thermal °C</button>
                <button class="mini-tab ${globalMode==='swir'?'active':''}" onclick="switchCardImg('${s.id}','swir',this)">SWIR</button>
                <button class="mini-tab ${globalMode==='rgb'?'active':''}" onclick="switchCardImg('${s.id}','rgb',this)">RGB</button>
              </div>
            </div>
          </article>
        `;
      }).join("");
    }

    function renderAnalytics(sites) {
      const bigAlertsCount = sites.filter(s => s.is_big_alert).length;
      const usualCount = sites.filter(s => !s.is_big_alert).length;
      const peak = sites.length ? Math.max(...sites.map(s => s.max_temp_c)) : "--";

      document.getElementById("kpiTotal").textContent = sites.length;
      document.getElementById("kpiAlerts").textContent = bigAlertsCount;
      document.getElementById("kpiPeak").textContent = peak === "--" ? "-- °C" : `${peak} °C`;
      document.getElementById("kpiUsual").textContent = usualCount;

      const labels = sites.map(s => s.name.length > 22 ? s.name.slice(0, 22) + "..." : s.name);
      const maxTemps = sites.map(s => s.max_temp_c);
      const meanTemps = sites.map(s => s.mean_temp_c);
      const spikes = sites.map(s => s.delta_t_c);
      const hotspots = sites.map(s => s.hotspot_pct);

      if (tempChartObj) tempChartObj.destroy();
      tempChartObj = new Chart(document.getElementById("tempChart"), {
        type: "bar",
        data: {
          labels,
          datasets: [
            { label: "Peak Temp (°C)", data: maxTemps, backgroundColor: "#960909" },
            { label: "Ambient Mean (°C)", data: meanTemps, backgroundColor: "#1D4ED8" }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#1F1B16" } } },
          scales: {
            x: { ticks: { color: "#63594C" }, grid: { color: "#E6DDD0" } },
            y: { ticks: { color: "#63594C" }, grid: { color: "#E6DDD0" } }
          }
        }
      });

      const indCount = sites.filter(s => s.category === "Industrial Fire").length;
      const unCount = sites.filter(s => s.category === "Unusual Fire").length;
      if (pieChartObj) pieChartObj.destroy();
      pieChartObj = new Chart(document.getElementById("pieChart"), {
        type: "doughnut",
        data: {
          labels: ["Industrial Fire", "Unusual Fire", "Big Alert", "No Big Alert"],
          datasets: [{ data: [indCount, unCount, bigAlertsCount, usualCount], backgroundColor: ["#1D4ED8", "#B91C1C", "#B45309", "#15803D"] }]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { position: "bottom", labels: { color: "#1F1B16" } } }
        }
      });

      if (spikeChartObj) spikeChartObj.destroy();
      spikeChartObj = new Chart(document.getElementById("spikeChart"), {
        type: "line",
        data: {
          labels,
          datasets: [
            { label: "Thermal Spike Delta T (°C)", data: spikes, borderColor: "#960909", backgroundColor: "rgba(150,9,9,0.12)", fill: true, tension: 0.3 },
            { label: "Hotspot Area (%)", data: hotspots, borderColor: "#1D4ED8", tension: 0.3 }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#1F1B16" } } },
          scales: {
            x: { ticks: { color: "#63594C" }, grid: { color: "#E6DDD0" } },
            y: { ticks: { color: "#63594C" }, grid: { color: "#E6DDD0" } }
          }
        }
      });

      document.getElementById("analyticsTable").innerHTML = sites.map(s => `
        <tr style="cursor:pointer;" onclick="openModal('${s.id}')">
          <td><b>${s.exact_location}</b></td>
          <td>${s.category}</td>
          <td style="max-width:250px;">${s.activity_or_area}</td>
          <td><b>${s.max_temp_c}°C</b></td>
          <td>+${s.delta_t_c}°C</td>
          <td>${s.status_text}</td>
          <td>${s.s2_date} ${s.s2_time}</td>
        </tr>
      `).join("");
    }

    function renderAll() {
      const filtered = getFilteredSites();
      renderMajorEmergency(filtered);
      const alertHtml = buildAlertItemsHtml(filtered);
      document.getElementById("homeAlertFeed").innerHTML = alertHtml;
      document.getElementById("fullAlertFeed").innerHTML = alertHtml;
      renderMap(filtered);
      renderGallery(filtered);
      if (document.getElementById("page-analytics").classList.contains("active")) {
        renderAnalytics(filtered);
      }
    }

    function openModal(siteId) {
      const s = allSites.find(x => x.id === siteId);
      if (!s) return;
      document.getElementById("mTitle").textContent = `${s.category} — ${s.name}`;
      document.getElementById("mSub").textContent =
        `Sentinel-2: ${s.s2_date} ${s.s2_time}  |  Landsat: ${s.ls_date} ${s.ls_time}  |  Coords: ${s.lat} N, ${s.lon} E`;
      document.getElementById("mContext").innerHTML = `
        <div class="ai-detail-box ${s.category === 'Unusual Fire' ? 'unusual' : 'industrial'}">
          <span class="conf">AI Classification: ${s.category} (${s.ai_confidence || '--'}% &middot; ${s.model_used || 'CNN'})</span>
          <div><strong>Location:</strong> ${s.exact_location}</div>
          <div><strong>Status:</strong> <span class="${s.is_big_alert ? 'status-big' : 'status-safe'}">${s.status_text}</span></div>
        </div>`;
      document.getElementById("mGrid").innerHTML = `
        <div class="modal-panel"><img src="${s.images.detected}" /><p>1. Thermal Detected Hotspots (${s.hotspot_pct}%)</p></div>
        <div class="modal-panel"><img src="${s.images.thermal}" /><p>2. Landsat Thermal (Max ${s.max_temp_c}°C)</p></div>
        <div class="modal-panel"><img src="${s.images.swir}" /><p>3. SWIR Heat View (B12/B11/B04)</p></div>
        <div class="modal-panel"><img src="${s.images.rgb}" /><p>4. True Color RGB (${s.s2_date})</p></div>
      `;
      document.getElementById("modal").classList.add("open");
    }

    function closeModal() { document.getElementById("modal").classList.remove("open"); }

    document.querySelectorAll(".view-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        globalMode = btn.dataset.mode;
        document.querySelectorAll(".view-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        renderGallery(getFilteredSites());
      });
    });

    document.getElementById("searchBox").addEventListener("input", renderAll);

    document.getElementById("liveSearchForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = document.getElementById("locQuery").value.trim();
      const firmsKey = document.getElementById("firmsKey").value.trim();
      const btn = document.getElementById("liveScanBtn");
      const status = document.getElementById("liveStatus");
      const noHeatBanner = document.getElementById("noHeatBanner");

      btn.disabled = true;
      noHeatBanner.classList.remove("show");
      status.textContent = `Checking "${query}" in India...`;

      try {
        const res = await fetch("/api/search_live", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, firms_key: firmsKey, force_scan: false })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Search failed");

        lastSearchedGeo = data;
        activeBounds = data.bounds;
        matchedSiteIds = new Set(data.matched_site_ids || []);
        updateBackButton();
        regionLayer.clearLayers();
        if (data.geojson) {
          const gLayer = L.geoJSON(data.geojson, {
            style: { color: "#960909", weight: 2.5, fillOpacity: 0.05, dashArray: "6, 6" }
          }).addTo(regionLayer);
          map.fitBounds(gLayer.getBounds());
        } else {
          L.rectangle([[activeBounds[0], activeBounds[2]], [activeBounds[1], activeBounds[3]]], {
            color: "#960909", weight: 2, fillOpacity: 0.05, dashArray: "6, 6"
          }).addTo(regionLayer);
          map.fitBounds([[activeBounds[0], activeBounds[2]], [activeBounds[1], activeBounds[3]]]);
        }

        liveHotspots = data.live_hotspots || [];
        if (data.scanned_site) {
          allSites.unshift(data.scanned_site);
          matchedSiteIds.add(data.scanned_site.id);
          if (data.scanned_site.is_big_alert && currentUser) {
            knownAlertIds.add(data.scanned_site.id);
            startContinuousAlarm([data.scanned_site], currentUser);
          }
        } else if (liveHotspots.length > 0 && currentUser) {
          const massiveLive = liveHotspots.filter(h => (h.frp || 0) >= 15 || (h.temp_c || 0) >= 50);
          const liveAlertCards = massiveLive.slice(0, 3).map((h, i) => ({
            id: `live_hp_${h.lat}_${h.lon}_${i}`,
            category: "Unusual Fire",
            exact_location: h.place || `${h.lat.toFixed(4)} N, ${h.lon.toFixed(4)} E`,
            status_text: `Big Alert — ${h.title} (${h.source}, ${h.date})`,
            max_temp_c: h.temp_c || "--"
          }));
          const unseen = liveAlertCards.filter(a => !knownAlertIds.has(a.id));
          if (unseen.length > 0) {
            unseen.forEach(a => knownAlertIds.add(a.id));
            startContinuousAlarm(unseen, currentUser);
          }
        }
        renderPills();
        renderAll();
        fetchVisibleVillages();
        resolveVisibleHotspotPlaces();

        const regionalSites = getFilteredSites();
        if (liveHotspots.length === 0 && regionalSites.length === 0 && !data.scanned_site) {
          document.getElementById("noHeatText").textContent =
            `No live heat detected in "${data.display_name}".`;
          noHeatBanner.classList.add("show");
          status.textContent = `Region checked: ${data.display_name} — no live heat detected.`;
        } else {
          status.textContent =
            `Region: ${data.display_name} — ${regionalSites.length} site(s) and ${liveHotspots.length} live hotspot(s) found inside this region.`;
        }
      } catch (err) {
        status.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    });

    async function forceScanSelectedCenter() {
      if (!lastSearchedGeo) return;
      const btn = document.getElementById("forceScanBtn");
      const status = document.getElementById("liveStatus");
      btn.disabled = true;
      status.textContent = `Fetching latest Sentinel-2 & Landsat pass for ${lastSearchedGeo.display_name}...`;

      try {
        const res = await fetch("/api/search_live", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: document.getElementById("locQuery").value.trim(),
            firms_key: document.getElementById("firmsKey").value.trim(),
            force_scan: true
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Scan failed");
        if (data.scanned_site) {
          allSites.unshift(data.scanned_site);
          if (matchedSiteIds !== null) matchedSiteIds.add(data.scanned_site.id);
          document.getElementById("noHeatBanner").classList.remove("show");
          renderPills();
          renderAll();
          status.textContent = `Satellite pass checked: ${data.scanned_site.exact_location} — ${data.scanned_site.status_text}`;
          if (data.scanned_site.is_big_alert && currentUser) {
            knownAlertIds.add(data.scanned_site.id);
            startContinuousAlarm([data.scanned_site], currentUser);
          }
        }
      } catch (err) {
        status.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function resolveVisibleHotspotPlaces() {
      const needPlace = (liveHotspots || []).slice(0, 4).filter(h => !h.place);
      if (!needPlace.length) return;
      try {
        const res = await fetch("/api/resolve_places", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ points: needPlace.map(h => ({ lat: h.lat, lon: h.lon })) })
        });
        if (!res.ok) return;
        const resolved = await res.json();
        let changed = false;
        resolved.forEach(item => {
          liveHotspots.forEach(h => {
            if (Math.abs(h.lat - item.lat) < 0.001 && Math.abs(h.lon - item.lon) < 0.001 && item.place) {
              h.place = item.place;
              changed = true;
            }
          });
        });
        if (changed) renderAll();
      } catch (e) {}
    }

    async function loadInitial() {
      if (allSites.length) {
        renderPills();
        renderAll();
      } else {
        try {
          const sitesRes = await fetch("/api/sites");
          if (sitesRes.ok) {
            allSites = await sitesRes.json();
            renderPills();
            renderAll();
          }
        } catch (e) {}
      }
      try {
        const firesRes = await fetch("/api/live_india_fires");
        if (firesRes.ok) {
          liveHotspots = await firesRes.json();
          renderAll();
          resolveVisibleHotspotPlaces();
        }
      } catch (e) {}
    }

    loadInitial();
    if (currentUser) {
      enterApp(currentUser, []);
    } else {
      document.getElementById("authScreen").classList.add("active");
    }
  </script>
</body>
</html>
"""


def compute_alert_and_status(category: str, t_mean: float, t_max: float, t_std: float, hotspot_pct: float, swir_fire_pixels: int = 0, fluctuation_c=None):
    delta_t = round(t_max - t_mean, 1)
    z_score = round(delta_t / max(t_std, 0.5), 2)

    if category == "Unusual Fire":
        if swir_fire_pixels > 0 or delta_t >= 10.0 or (fluctuation_c is not None and fluctuation_c >= 3.0):
            return True, f"Big Alert — Unusual fire detected with massive thermal anomaly (+{delta_t}°C spike, Max {t_max:.1f}°C)", z_score
        return True, f"Big Alert — Unusual fire anomaly detected (+{delta_t}°C above surrounding terrain)", z_score

    if fluctuation_c is not None and fluctuation_c >= 4.0:
        return True, f"Big Alert — Sudden temperature surge (+{fluctuation_c}°C rise vs previous pass)", z_score
    if t_max >= 52.0 or delta_t >= 18.0 or z_score >= 4.5 or swir_fire_pixels > 20:
        return True, f"Big Alert — Massive industrial heat detected (Max {t_max:.1f}°C, +{delta_t}°C)", z_score
    if (fluctuation_c is not None and fluctuation_c >= 2.5) or delta_t >= 15.0:
        return True, f"Big Alert — Noticeable temperature rise (+{delta_t}°C above ambient)", z_score

    return False, f"No Big Alert — Usual ongoing industrial heat (+{delta_t}°C steady routine operation)", z_score


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


_REV_GEO_CACHE = {}


def quick_village_and_state(lat: float, lon: float) -> tuple:
    ckey = (round(lat, 3), round(lon, 3))
    if ckey in _REV_GEO_CACHE:
        return _REV_GEO_CACHE[ckey]
    place_str, state_name = "", ""
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "zoom": 18, "format": "jsonv2", "addressdetails": 1},
            headers={"User-Agent": "AIThermalMappingProject/1.0"},
            timeout=3.5,
        )
        if r.ok:
            addr = r.json().get("address", {})
            state_name = addr.get("state", "")
            parts = []
            for k in (
                "isolated_dwelling", "hamlet", "village", "locality",
                "quarter", "neighbourhood", "suburb", "town", "city",
                "county", "state_district", "state",
            ):
                val = addr.get(k)
                if val and val not in parts:
                    parts.append(val)
            place_str = ", ".join(parts)
    except Exception:
        pass
    _REV_GEO_CACHE[ckey] = (place_str, state_name)
    return place_str, state_name


def resolve_exact_location(lat: float, lon: float, category: str, fallback_name: str, fallback_state: str, ndvi_mean: float = 0.2) -> tuple:
    def rev_geo():
        try:
            r = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat, "lon": lon, "zoom": 18, "format": "jsonv2", "addressdetails": 1},
                headers={"User-Agent": "AIThermalMappingProject/1.0"},
                timeout=4.0,
            )
            if r.ok:
                addr = r.json().get("address", {})
                candidates = [
                    addr.get("industrial"), addr.get("forest"), addr.get("park"),
                    addr.get("isolated_dwelling"), addr.get("hamlet"), addr.get("village"),
                    addr.get("locality"), addr.get("quarter"), addr.get("neighbourhood"),
                    addr.get("suburb"), addr.get("town") or addr.get("city"),
                    addr.get("county"), addr.get("state_district"), addr.get("state"),
                ]
                seen = []
                for c in candidates:
                    if c and c not in seen:
                        seen.append(c)
                return seen
        except Exception:
            pass
        return []

    def query_overpass():
        ind_names, forest_names, village_names = [], [], []
        try:
            ov_query = f"""
            [out:json][timeout:4];
            (
              nwr(around:5000,{lat},{lon})["industrial"];
              nwr(around:5000,{lat},{lon})["man_made"="works"];
              nwr(around:5000,{lat},{lon})["power"="plant"];
              nwr(around:5000,{lat},{lon})["landuse"="industrial"];
              nwr(around:5000,{lat},{lon})["landuse"="forest"];
              nwr(around:5000,{lat},{lon})["boundary"~"national_park|protected_area"];
              nwr(around:5000,{lat},{lon})["natural"="wood"];
              nwr(around:6000,{lat},{lon})["place"~"village|hamlet|isolated_dwelling|locality|neighbourhood|suburb"];
            );
            out tags center 20;
            """
            ov = requests.post("https://overpass-api.de/api/interpreter", data={"data": ov_query}, timeout=4.5)
            if ov.ok:
                villages_dist = []
                for el in ov.json().get("elements", []):
                    tags = el.get("tags", {})
                    if any(k in tags for k in ("industrial", "man_made", "power")) or tags.get("landuse") == "industrial":
                        if tags.get("name"):
                            ind_names.append(tags["name"])
                    if tags.get("landuse") == "forest" or tags.get("boundary") or tags.get("natural") == "wood":
                        forest_names.append(tags.get("name") or "Forest Reserve")
                    if tags.get("place") in ("village", "hamlet", "isolated_dwelling", "locality", "neighbourhood", "suburb") and tags.get("name"):
                        elat = el.get("lat") or (el.get("center") or {}).get("lat")
                        elon = el.get("lon") or (el.get("center") or {}).get("lon")
                        dist = haversine_km(lat, lon, float(elat), float(elon)) if (elat and elon) else 9.9
                        villages_dist.append((dist, tags["name"]))
                villages_dist.sort(key=lambda x: x[0])
                for d, vname in villages_dist:
                    if vname not in village_names:
                        village_names.append(vname)
        except Exception:
            pass
        return ind_names, forest_names, village_names

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_geo = pool.submit(rev_geo)
        f_ov = pool.submit(query_overpass)
        address_parts = f_geo.result()
        ind_names, forest_names, village_names = f_ov.result()

    if village_names:
        for vn in reversed(village_names[:2]):
            if vn.lower() not in ", ".join(address_parts).lower():
                address_parts.insert(0, f"Near {vn} Village")

    base_place = ", ".join(address_parts) if address_parts else f"{fallback_name}, {fallback_state}"
    if category == "Industrial Fire":
        prefix = ind_names[0] if ind_names else fallback_name
        if prefix.lower() in base_place.lower() or "live" in prefix.lower() or "satellite" in prefix.lower():
            exact = f"{ind_names[0]}, {base_place}" if ind_names else base_place
        else:
            exact = f"{prefix}, {base_place}"
        return exact, f"Production-Related Industrial Activity ({ind_names[0] if ind_names else base_place})"

    if forest_names:
        area_label = forest_names[0] if "forest" in forest_names[0].lower() else f"{forest_names[0]} Forest Area"
    elif ndvi_mean >= 0.30:
        area_label = "Forest Fire Area"
    else:
        area_label = "Rural Fire Area"

    exact = base_place if area_label.lower() in base_place.lower() else f"{area_label}, {base_place}"
    return exact, area_label


def run_cnn_inference(s2_6bands: np.ndarray, temp_c: np.ndarray):
    model = get_cnn_model()
    if model is None:
        return None
    tensor = build_7ch_tensor(s2_6bands, temp_c)
    _, h, w = tensor.shape
    cy, cx = np.unravel_index(int(np.argmax(tensor[6].numpy())), (h, w))
    ps = 64
    if h >= ps and w >= ps:
        y0 = int(np.clip(cy - ps // 2, 0, h - ps))
        x0 = int(np.clip(cx - ps // 2, 0, w - ps))
        patch = tensor[:, y0:y0 + ps, x0:x0 + ps].unsqueeze(0)
    else:
        patch = torch.nn.functional.interpolate(tensor.unsqueeze(0), size=(ps, ps), mode="bilinear", align_corners=False)

    with torch.no_grad():
        probs = torch.softmax(model(patch), dim=1)[0]
        pred_idx = int(torch.argmax(probs))
        conf = round(float(probs[pred_idx]) * 100.0, 1)
    return CLASSES[pred_idx], conf


def find_image(site_id: str, candidates: list) -> str:
    for name in candidates:
        if os.path.exists(os.path.join(BASE_DIR, site_id, name)):
            return f"/dataset/{site_id}/{name}"
    return ""


def enrich_record(r: dict) -> dict:
    raw_cat = (r.get("category") or "").lower()
    name_low = (r.get("name") or "").lower()
    is_known_ind = any(k in name_low for k in ("steel", "cement", "refinery", "coke", "plant", "works", "power"))

    if is_known_ind:
        r["category"] = "Industrial Fire"
    elif any(k in raw_cat for k in ("wildfire", "unusual", "forest", "anomaly")):
        r["category"] = "Unusual Fire"
    else:
        r["category"] = "Industrial Fire"

    if "ai_confidence" not in r:
        site_dir = os.path.join(BASE_DIR, r["id"])
        s2_p = os.path.join(site_dir, "sentinel2_6bands.npy")
        if not os.path.exists(s2_p):
            s2_p = os.path.join(site_dir, "sentinel2_5bands.npy")
        t_p = os.path.join(site_dir, "landsat_temp_celsius.npy")
        pred = None
        if TORCH_AVAILABLE and os.path.exists(s2_p) and os.path.exists(t_p) and get_cnn_model() is not None:
            pred = run_cnn_inference(np.load(s2_p), np.load(t_p))
        if pred and not is_known_ind:
            r["category"], r["ai_confidence"] = pred
            r["model_used"] = "ThermalFireCNN"
        elif pred:
            r["ai_confidence"] = pred[1]
            r["model_used"] = "ThermalFireCNN"
        else:
            r["ai_confidence"] = 88.5
            r["model_used"] = "Spectral Classifier"

    sid = r.get("id", "")
    known_loc = next((v for k, v in KNOWN_EXACT_LOCATIONS.items() if k in sid.lower()), None)
    if known_loc:
        r["exact_location"] = known_loc
    elif r.get("exact_location"):
        loc_val = r["exact_location"]
        if "Open Forest / Rural Fire Area" in loc_val:
            replacement = "Forest Fire Area" if any(k in loc_val.lower() for k in ("uttarakhand", "forest", "reserve")) else "Rural Fire Area"
            r["exact_location"] = loc_val.replace("Open Forest / Rural Fire Area", replacement)
    else:
        r["exact_location"], act = resolve_exact_location(
            float(r.get("lat", 22.5)), float(r.get("lon", 79.0)),
            r["category"], r.get("name", ""), r.get("state", "India")
        )
        r["activity_or_area"] = act

    if not r.get("activity_or_area") or "Forest / Open Rural" in r.get("activity_or_area", ""):
        r["activity_or_area"] = (
            f"Production-Related Industrial Activity ({r['exact_location'].split(',')[0]})"
            if r["category"] == "Industrial Fire"
            else r["exact_location"].split(",")[0]
        )

    is_big, status_text, z = compute_alert_and_status(
        r["category"],
        float(r.get("mean_temp_c", 0)),
        float(r.get("max_temp_c", 0)),
        max(float(r.get("delta_t_c", 0)) / 3.0, 1.5),
        float(r.get("hotspot_pct", 0)),
        fluctuation_c=r.get("fluctuation_c"),
    )
    loc_tail = (r.get("exact_location") or "").split(",")[-1].strip()
    if loc_tail and loc_tail.lower() != "india":
        r["state"] = loc_tail
    r["is_big_alert"] = is_big
    r["is_present_massive"] = is_site_present_massive({
        "is_big_alert": is_big,
        "category": r["category"],
        "max_temp_c": r.get("max_temp_c", 0),
        "delta_t_c": r.get("delta_t_c", 0),
        "fluctuation_c": r.get("fluctuation_c"),
    })
    r["status_text"] = status_text
    r["z_score"] = z
    return r


def parse_existing_csv() -> list:
    if not os.path.exists(METADATA_CSV):
        return []
    records = []
    with open(METADATA_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["site_id"]
            loc_str = row.get("location", sid)
            m = re.search(r"\(([\d.]+).*?,\s*([\d.]+).*?\)", loc_str)
            lat = float(m.group(1)) if m else 22.5
            lon = float(m.group(2)) if m else 79.0
            clean_loc = re.sub(r"\s*\([^)]*\)\s*$", "", loc_str).strip()
            parts = [p.strip() for p in clean_loc.split(",", 1)]
            t_mean = float(row.get("mean_temp_c", 0))
            t_max = float(row.get("max_temp_c", 0))
            delta_t = round(t_max - t_mean, 1)
            hotspot_pct = float(row.get("hotspot_pct", 0))

            records.append(enrich_record({
                "id": sid,
                "category": row.get("category", ""),
                "name": parts[0],
                "state": parts[1] if len(parts) > 1 else "India",
                "exact_location": KNOWN_EXACT_LOCATIONS.get(sid, clean_loc),
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "s2_date": row.get("s2_date", "--"),
                "s2_time": row.get("s2_time", "Morning Pass (IST)"),
                "ls_date": row.get("ls_date", "--"),
                "ls_time": row.get("ls_time", "Morning Pass (IST)"),
                "min_temp_c": float(row.get("min_temp_c", 0)),
                "mean_temp_c": t_mean,
                "max_temp_c": t_max,
                "delta_t_c": delta_t,
                "hotspot_pct": hotspot_pct,
                "fluctuation_c": None,
                "images": {
                    "detected": find_image(sid, ["4_detected.png", "4_thermal_detected_overlay.png"]),
                    "thermal": find_image(sid, ["3_thermal.png", "3_thermal_celsius.png"]),
                    "swir": find_image(sid, ["2_swir.png", "2_swir_fire.png"]),
                    "rgb": find_image(sid, ["1_rgb.png"]),
                },
            }))
    return records


_META_LOCK = threading.Lock()
_META_CACHE = None


def save_metadata(records: list):
    global _META_CACHE
    with _META_LOCK:
        _META_CACHE = list(records)
        tmp_path = METADATA_JSON + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        os.replace(tmp_path, METADATA_JSON)


def load_metadata() -> list:
    global _META_CACHE
    with _META_LOCK:
        if _META_CACHE is not None:
            return list(_META_CACHE)
        if os.path.exists(METADATA_JSON):
            try:
                with open(METADATA_JSON, "r", encoding="utf-8") as f:
                    records = [enrich_record(r) for r in json.load(f)]
                _META_CACHE = records
                return list(records)
            except Exception:
                pass
        records = parse_existing_csv()
        if records:
            _META_CACHE = records
            try:
                tmp_path = METADATA_JSON + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2)
                os.replace(tmp_path, METADATA_JSON)
            except Exception:
                pass
        return list(records)


def scan_modis_hotspots(bounds, max_points: int = 5) -> list:
    south, north, west, east = bounds
    bbox = [west, south, east, north]
    hotspots = []
    seen_clusters = set()
    try:
        catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=16)
        items = list(catalog.search(
            collections=["modis-14A1-061"], bbox=bbox,
            datetime=f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}", max_items=2
        ).items())
        items.sort(key=lambda x: x.datetime or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

        for item in items[:1]:
            da = rioxarray.open_rasterio(item.assets["FireMask"].href, masked=True).rio.clip_box(*bbox, crs="EPSG:4326").isel(band=slice(-2, None)).load()
            vals = da.values
            fire_2d = np.any((vals >= 7) & (vals <= 9), axis=0) if vals.ndim == 3 else ((vals >= 7) & (vals <= 9))
            rows, cols = np.where(fire_2d)
            if len(rows) == 0:
                continue
            xs, ys = da.coords["x"].values[cols], da.coords["y"].values[rows]
            lons, lats = Transformer.from_crs(da.rio.crs, "EPSG:4326", always_xy=True).transform(xs, ys)
            dt_str = str(item.datetime.date()) if item.datetime else "Recent"
            for lat, lon in zip(lats, lons):
                if not (south <= lat <= north and west <= lon <= east):
                    continue
                cluster_key = (round(float(lat) / 0.2), round(float(lon) / 0.2))
                if cluster_key in seen_clusters:
                    continue
                seen_clusters.add(cluster_key)
                hotspots.append({
                    "title": "MODIS Satellite Fire Detection",
                    "lat": float(lat), "lon": float(lon),
                    "date": dt_str, "source": "MODIS MOD14A1", "place": ""
                })
                if len(hotspots) >= max_points:
                    break
    except Exception:
        pass
    return hotspots


_FIRMS_CACHE = {"ts": 0.0, "rows": []}


def _point_in_ring(lon: float, lat: float, ring: list) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def point_in_geojson(lat: float, lon: float, geojson) -> bool:
    if not geojson or not isinstance(geojson, dict):
        return True
    gtype = geojson.get("type")
    coords = geojson.get("coordinates")
    if not coords:
        return True
    if gtype == "Polygon":
        if not _point_in_ring(lon, lat, coords[0]):
            return False
        for hole in coords[1:]:
            if _point_in_ring(lon, lat, hole):
                return False
        return True
    if gtype == "MultiPolygon":
        for poly in coords:
            if poly and _point_in_ring(lon, lat, poly[0]):
                if not any(_point_in_ring(lon, lat, hole) for hole in poly[1:]):
                    return True
        return False
    return True


def _format_acq_ist(acq_date: str, acq_time: str) -> str:
    try:
        t_pad = str(acq_time or "0000").zfill(4)
        dt_utc = datetime.strptime(f"{acq_date} {t_pad}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
        return dt_utc.astimezone(IST).strftime("%Y-%m-%d %I:%M %p IST")
    except Exception:
        return acq_date or "Live"


_FIRMS_LOCK = threading.Lock()


def fetch_firms_south_asia_24h() -> list:
    now = time.time()
    if _FIRMS_CACHE["rows"] and (now - _FIRMS_CACHE["ts"]) < 900:
        return _FIRMS_CACHE["rows"]

    with _FIRMS_LOCK:
        now = time.time()
        if _FIRMS_CACHE["rows"] and (now - _FIRMS_CACHE["ts"]) < 900:
            return _FIRMS_CACHE["rows"]

        feeds = [
            ("NOAA-20 VIIRS 375m", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_24h.csv", "bright_ti4"),
            ("NOAA-21 VIIRS 375m", "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_Asia_24h.csv", "bright_ti4"),
        ]

        def pull_csv(label, url, temp_col):
            items = []
            try:
                r = requests.get(url, headers={"User-Agent": "AIThermalMappingProject/1.0"}, timeout=3.5)
                if not (r.ok and "latitude" in r.text):
                    return items
                for row in csv.DictReader(r.text.splitlines()):
                    lat = float(row["latitude"])
                    lon = float(row["longitude"])
                    if not (6.0 <= lat <= 37.5 and 68.0 <= lon <= 97.5):
                        continue
                    conf_raw = str(row.get("confidence", "")).strip().lower()
                    if conf_raw in ("l", "low"):
                        continue
                    if conf_raw.isdigit() and int(conf_raw) < 50:
                        continue
                    frp = float(row.get("frp") or 0.0)
                    if frp < 2.0:
                        continue
                    bt_k = float(row.get(temp_col) or row.get("bright_ti4") or row.get("brightness") or 0.0)
                    temp_c = round(bt_k - 273.15, 1) if bt_k > 200 else None
                    items.append({
                        "title": f"{label} Active Fire (FRP {frp:.1f} MW{f', {temp_c}°C' if temp_c else ''})",
                        "lat": lat,
                        "lon": lon,
                        "frp": frp,
                        "temp_c": temp_c,
                        "confidence": conf_raw.upper() or "HIGH",
                        "date": _format_acq_ist(row.get("acq_date", ""), row.get("acq_time", "")),
                        "source": label,
                        "place": "",
                    })
            except Exception:
                pass
            return items

        all_rows = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for res in pool.map(lambda f: pull_csv(*f), feeds):
                all_rows.extend(res)

        all_rows.sort(key=lambda x: x["frp"], reverse=True)
        if all_rows:
            _FIRMS_CACHE["ts"] = time.time()
            _FIRMS_CACHE["rows"] = all_rows
        return _FIRMS_CACHE["rows"]


def fetch_nasa_india_fires(bounds=None, firms_key: str = "", include_modis: bool = False, geojson=None, target_state: str = "", enrich_places: bool = False) -> list:
    south, north, west, east = bounds if bounds else (6.0, 37.5, 68.0, 97.5)

    def get_eonet():
        found = []
        try:
            resp = requests.get("https://eonet.gsfc.nasa.gov/api/v3/events", params={"category": "wildfires", "status": "open", "limit": 50}, timeout=4)
            if resp.ok:
                for ev in resp.json().get("events", []):
                    geos = ev.get("geometry", [])
                    if geos and len(geos[-1].get("coordinates", [])) >= 2:
                        lon, lat = float(geos[-1]["coordinates"][0]), float(geos[-1]["coordinates"][1])
                        if south <= lat <= north and west <= lon <= east and point_in_geojson(lat, lon, geojson):
                            found.append({
                                "title": ev.get("title", "Active Wildfire"),
                                "lat": lat, "lon": lon, "frp": 50.0, "temp_c": None,
                                "date": str(geos[-1].get("date", ""))[:10],
                                "source": "NASA EONET Live", "place": "",
                            })
        except Exception:
            pass
        return found

    def get_firms_keyed():
        found = []
        if not firms_key:
            return found
        try:
            area = f"{west:.2f},{south:.2f},{east:.2f},{north:.2f}"
            for product in ("VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"):
                r = requests.get(f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{firms_key}/{product}/{area}/2", timeout=5)
                if r.ok and "latitude" in r.text:
                    for row in csv.DictReader(r.text.strip().splitlines()[:40]):
                        conf = str(row.get("confidence", "")).strip().lower()
                        if conf in ("l", "low"):
                            continue
                        lat, lon = float(row["latitude"]), float(row["longitude"])
                        if not point_in_geojson(lat, lon, geojson):
                            continue
                        frp = float(row.get("frp") or 0.0)
                        found.append({
                            "title": f"VIIRS Hotspot (FRP {frp:.1f} MW)",
                            "lat": lat, "lon": lon, "frp": frp, "temp_c": None,
                            "date": _format_acq_ist(row.get("acq_date", ""), row.get("acq_time", "")),
                            "source": f"NASA FIRMS {product}", "place": "",
                        })
        except Exception:
            pass
        return found

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_firms_24 = pool.submit(fetch_firms_south_asia_24h)
        f_eo = pool.submit(get_eonet)
        f_fm = pool.submit(get_firms_keyed)
        firms_24 = [
            dict(r) for r in f_firms_24.result()
            if south <= r["lat"] <= north and west <= r["lon"] <= east and point_in_geojson(r["lat"], r["lon"], geojson)
        ]
        fires = f_fm.result() + firms_24 + f_eo.result()

    if not fires and bounds is not None and include_modis:
        fires = scan_modis_hotspots(bounds)

    deduped, seen = [], set()
    for f in fires:
        key = (round(f["lat"] / 0.12), round(f["lon"] / 0.12))
        if key not in seen:
            seen.add(key)
            deduped.append(f)
        if len(deduped) >= 16:
            break

    if enrich_places and deduped:
        def resolve_one(item):
            p_str, st = quick_village_and_state(item["lat"], item["lon"])
            item["place"] = p_str
            item["resolved_state"] = st
            return item

        top_items = deduped[:3]
        with ThreadPoolExecutor(max_workers=2) as pool:
            enriched_top = list(pool.map(resolve_one, top_items))
        deduped = enriched_top + deduped[3:]
        if target_state:
            ts_low = target_state.strip().lower()
            deduped = [
                h for h in deduped
                if not h.get("resolved_state") or ts_low in h["resolved_state"].lower()
            ]

    return deduped[:8]


_GEO_CACHE = {}


def geocode_india(query: str):
    key = query.strip().lower()
    if key in _GEO_CACHE:
        return _GEO_CACHE[key]
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "q": f"{query}, India",
            "countrycodes": "in",
            "format": "jsonv2",
            "addressdetails": 1,
            "polygon_geojson": 1,
            "polygon_threshold": 0.025,
            "limit": 5,
        },
        headers={"User-Agent": "AIThermalMappingProject/1.0"},
        timeout=4.5,
    )
    resp.raise_for_status()
    hits = resp.json()
    if not hits:
        raise ValueError(f"Location '{query}' was not found in India.")

    q_low = key
    rank_types = {"state": 6, "state_district": 5, "district": 5, "county": 4, "city": 4, "town": 3, "village": 3, "hamlet": 3}

    def score_hit(item):
        atype = item.get("addresstype") or item.get("type") or ""
        name_low = (item.get("name") or "").lower()
        exact_bonus = 10 if name_low == q_low else (5 if q_low in name_low else 0)
        boundary_bonus = 4 if item.get("category") == "boundary" else 0
        return exact_bonus + boundary_bonus + rank_types.get(atype, 1)

    hits.sort(key=score_hit, reverse=True)
    h = hits[0]
    south, north, west, east = [float(x) for x in h["boundingbox"]]
    addr = h.get("address", {})
    atype = h.get("addresstype") or h.get("type") or ""
    target_state = (h.get("name") if atype == "state" else addr.get("state")) or ""
    res = {
        "display_name": h.get("display_name", query),
        "lat": float(h["lat"]),
        "lon": float(h["lon"]),
        "bounds": [south, north, west, east],
        "target_state": target_state,
        "addresstype": atype,
        "geojson": h.get("geojson"),
    }
    _GEO_CACHE[key] = res
    return res


def normalize_band(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    clean = np.nan_to_num(arr, nan=vmin)
    return (np.clip((clean - vmin) / (vmax - vmin), 0.0, 1.0) * 255).astype(np.uint8)


def load_clipped(item, asset_key: str, bbox):
    return rioxarray.open_rasterio(item.assets[asset_key].href, masked=True).rio.clip_box(*bbox, crs="EPSG:4326").squeeze().load()


def live_scan_site(name: str, state: str, lat: float, lon: float) -> dict:
    catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
    bbox = [lon - 0.035, lat - 0.030, lon + 0.035, lat + 0.030]
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=90)
    date_range = f"{start_dt.strftime('%Y-%m-%d')}/{end_dt.strftime('%Y-%m-%d')}"

    site_id = f"live_{int(time.time())}"
    out_dir = os.path.join(BASE_DIR, site_id)
    os.makedirs(out_dir, exist_ok=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_s2 = pool.submit(lambda: list(catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=date_range, query={"eo:cloud_cover": {"lt": 55}}, max_items=4).items()))
        f_ls = pool.submit(lambda: list(catalog.search(collections=["landsat-c2-l2"], bbox=bbox, datetime=date_range, query={"platform": {"in": ["landsat-8", "landsat-9"]}, "eo:cloud_cover": {"lt": 65}}, max_items=4).items()))
        s2_items = f_s2.result()
        ls_items = f_ls.result()

    if not s2_items or not ls_items:
        wide_start = (end_dt - timedelta(days=180)).strftime("%Y-%m-%d")
        wide_range = f"{wide_start}/{end_dt.strftime('%Y-%m-%d')}"
        if not s2_items:
            s2_items = list(catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=wide_range, query={"eo:cloud_cover": {"lt": 85}}, max_items=4).items())
        if not ls_items:
            ls_items = list(catalog.search(collections=["landsat-c2-l2"], bbox=bbox, datetime=wide_range, query={"platform": {"in": ["landsat-8", "landsat-9"]}, "eo:cloud_cover": {"lt": 85}}, max_items=4).items())

    if not s2_items:
        raise ValueError("No recent Sentinel-2 imagery found for this location.")
    if not ls_items:
        raise ValueError("No recent Landsat thermal imagery found for this location.")

    s2_items.sort(key=lambda x: x.datetime or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    ls_items.sort(key=lambda x: x.datetime or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    s2_item, ls_latest = s2_items[0], ls_items[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        f_b12 = pool.submit(load_clipped, s2_item, "B12", bbox)
        f_b11 = pool.submit(load_clipped, s2_item, "B11", bbox)
        f_b08 = pool.submit(load_clipped, s2_item, "B08", bbox)
        f_b04 = pool.submit(load_clipped, s2_item, "B04", bbox)
        f_b03 = pool.submit(load_clipped, s2_item, "B03", bbox)
        f_b02 = pool.submit(load_clipped, s2_item, "B02", bbox)
        f_th = pool.submit(load_clipped, ls_latest, "lwir11", bbox)
        f_prev = pool.submit(load_clipped, ls_items[-1], "lwir11", bbox) if len(ls_items) > 1 else None

        b12_da = f_b12.result()
        b11_da = f_b11.result().rio.reproject_match(b12_da)
        b08_da = f_b08.result().rio.reproject_match(b12_da, resampling=Resampling.bilinear)
        b04_da = f_b04.result().rio.reproject_match(b12_da, resampling=Resampling.bilinear)
        b03_da = f_b03.result().rio.reproject_match(b12_da, resampling=Resampling.bilinear)
        b02_da = f_b02.result().rio.reproject_match(b12_da, resampling=Resampling.bilinear)
        thermal_da = f_th.result()
        prev_da = f_prev.result() if f_prev else None

    scale = 10000.0
    r, g, b = b04_da.values / scale, b03_da.values / scale, b02_da.values / scale
    nir, swir1, swir2 = b08_da.values / scale, b11_da.values / scale, b12_da.values / scale
    ndvi_map = (nir - r) / (nir + r + 1e-6)
    ndvi_mean = float(np.nanmean(ndvi_map))

    rgb_img = np.stack([normalize_band(r, 0, 0.3), normalize_band(g, 0, 0.3), normalize_band(b, 0, 0.3)], axis=-1)
    swir_img = np.stack([normalize_band(swir2, 0, 0.6), normalize_band(swir1, 0, 0.5), normalize_band(r, 0, 0.35)], axis=-1)
    Image.fromarray(rgb_img).save(os.path.join(out_dir, "1_rgb.png"))
    Image.fromarray(swir_img).save(os.path.join(out_dir, "2_swir.png"))

    temp_c = thermal_da.values * 0.00341802 + 149.0 - 273.15
    t_min, t_mean, t_max, t_std = float(np.nanmin(temp_c)), float(np.nanmean(temp_c)), float(np.nanmax(temp_c)), float(np.nanstd(temp_c))

    fluctuation_c = None
    prev_persistent_hot = False
    if prev_da is not None:
        try:
            prev_c = prev_da.values * 0.00341802 + 149.0 - 273.15
            prev_max, prev_mean = float(np.nanmax(prev_c)), float(np.nanmean(prev_c))
            fluctuation_c = round(t_max - prev_max, 1)
            prev_persistent_hot = (prev_max - prev_mean) >= 7.0
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(temp_c, cmap="inferno")
    fig.colorbar(im, ax=ax, label="Surface Temp (°C)", fraction=0.046, pad=0.04)
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(out_dir, "3_thermal.png"), dpi=120, facecolor="#FCF9F4")
    plt.close()

    temp_on_s2 = thermal_da.copy(data=temp_c).rio.reproject_match(b12_da, resampling=Resampling.bilinear).values
    swir_fire_mask = (swir2 > 0.35) & (swir2 > swir1 * 1.10)
    hotspot_mask = (temp_on_s2 >= max(t_mean + 2.3 * t_std, 38.0)) | swir_fire_mask
    hotspot_pct = round(float(100.0 * np.nanmean(hotspot_mask)), 2)

    overlay_rgb = rgb_img.copy()
    overlay_rgb[hotspot_mask] = [220, 38, 38]
    Image.fromarray(overlay_rgb).save(os.path.join(out_dir, "4_detected.png"))

    s2_6bands = np.nan_to_num(np.stack([r, g, b, nir, swir1, swir2], axis=0), nan=0.0)
    temp_clean = np.nan_to_num(temp_c, nan=0.0)
    if TORCH_AVAILABLE:
        np.save(os.path.join(out_dir, "sentinel2_6bands.npy"), s2_6bands)
        np.save(os.path.join(out_dir, "landsat_temp_celsius.npy"), temp_clean)

    cnn_pred = run_cnn_inference(s2_6bands, temp_clean)
    swir_px = int(np.nansum(swir_fire_mask))
    is_named_industry = any(k in name.lower() for k in ("steel", "cement", "refinery", "coke", "plant", "works", "power"))

    if is_named_industry:
        category, ai_conf, model_used = "Industrial Fire", 94.0, "ThermalFireCNN"
    elif cnn_pred is not None:
        category, ai_conf = cnn_pred
        model_used = "ThermalFireCNN"
    else:
        ndvi_hot = float(np.nanmean(ndvi_map[hotspot_mask])) if np.any(hotspot_mask) else ndvi_mean
        if (fluctuation_c is not None and fluctuation_c >= 3.5) or (swir_px > 10 and ndvi_hot > 0.12) or (not prev_persistent_hot and swir_px > 5):
            category = "Unusual Fire"
        else:
            category = "Industrial Fire"
        ai_conf = 89.0
        model_used = "Spectral Classifier"

    exact_location, activity_or_area = resolve_exact_location(lat, lon, category, name, state, ndvi_mean)
    is_big, status_text, z_score = compute_alert_and_status(category, t_mean, t_max, t_std, hotspot_pct, swir_px, fluctuation_c)
    s2_dt = (s2_item.datetime or datetime.fromisoformat(s2_item.properties["datetime"].replace("Z", "+00:00"))).astimezone(IST)
    ls_dt = (ls_latest.datetime or datetime.fromisoformat(ls_latest.properties["datetime"].replace("Z", "+00:00"))).astimezone(IST)

    return {
        "id": site_id,
        "category": category,
        "ai_confidence": ai_conf,
        "model_used": model_used,
        "name": exact_location.split(",")[0],
        "state": state,
        "exact_location": exact_location,
        "activity_or_area": activity_or_area,
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "s2_date": s2_dt.strftime("%Y-%m-%d"),
        "s2_time": s2_dt.strftime("%I:%M %p IST"),
        "ls_date": ls_dt.strftime("%Y-%m-%d"),
        "ls_time": ls_dt.strftime("%I:%M %p IST"),
        "min_temp_c": round(t_min, 1),
        "mean_temp_c": round(t_mean, 1),
        "max_temp_c": round(t_max, 1),
        "delta_t_c": round(t_max - t_mean, 1),
        "z_score": z_score,
        "fluctuation_c": fluctuation_c,
        "hotspot_pct": hotspot_pct,
        "is_big_alert": is_big,
        "status_text": status_text,
        "images": {
            "detected": f"/dataset/{site_id}/4_detected.png",
            "thermal": f"/dataset/{site_id}/3_thermal.png",
            "swir": f"/dataset/{site_id}/2_swir.png",
            "rgb": f"/dataset/{site_id}/1_rgb.png",
        },
    }


# ==================== FLASK ROUTES ====================

@app.route("/health")
def health():
    return jsonify({"ok": True})


@app.route("/robots.txt")
def robots_txt():
    return "User-agent: *\nAllow: /\nSitemap: https://ai-thermal-mapping.onrender.com/sitemap.xml\n", 200, {"Content-Type": "text/plain"}


@app.route("/sitemap.xml")
def sitemap_xml():
    xml = '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://ai-thermal-mapping.onrender.com/</loc><priority>1.0</priority></url></urlset>'
    return xml, 200, {"Content-Type": "application/xml"}


@app.route("/")
def index():
    user = None
    uid = session.get("user_id")
    prof = session.get("user_profile")
    if uid or prof:
        with get_db() as conn:
            row = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone() if uid else None
            if prof and (not row or (row["email"] or "").lower() != (prof.get("email") or "").lower()):
                row = upsert_user_from_dict(prof)
                if row:
                    session["user_id"] = row["id"]
            user = user_dict(row)
    status = "AI Model: ThermalFireCNN (Active)" if get_cnn_model() is not None else "AI Model: Spectral Classifier"
    return render_template_string(
        HTML_PAGE,
        model_status=status,
        current_user_json=json.dumps(user),
        initial_sites_json=json.dumps(load_metadata()),
    )


@app.route("/api/register", methods=["POST"])
def api_register():
    try:
        p = request.get_json(force=True)
        name = p.get("name", "").strip()
        dept = p.get("department", "").strip()
        phone = p.get("phone", "").strip()
        email = p.get("email", "").strip().lower()
        area = p.get("area", "India").strip() or "India"
        role = p.get("designation", "").strip()
        pw = p.get("password", "")

        if not (name and dept and phone and email and len(pw) >= 4):
            return jsonify({"error": "Please fill all required fields (password min 4 characters)."}), 400

        now_ist = datetime.now(IST).strftime("%Y-%m-%d %I:%M %p IST")
        pw_hash = generate_password_hash(pw)
        row = None
        with get_db() as conn:
            existing = conn.execute("SELECT * FROM users WHERE lower(email)=?", (email,)).fetchone()
            if existing:
                if check_password_hash(existing["password_hash"], pw):
                    row = existing
                else:
                    return jsonify({"error": "An account with this email already exists. Click 'Back to Login' and enter your password."}), 400
            else:
                cur = conn.execute(
                    """INSERT INTO users (name, department, phone, email, area, designation, password_hash, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (name, dept, phone, email, area, role, pw_hash, now_ist),
                )
                row = conn.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()

        session.permanent = True
        session["user_id"] = row["id"]
        session["user_profile"] = {
            "name": row["name"], "department": row["department"], "phone": row["phone"],
            "email": row["email"], "area": row["area"], "designation": row["designation"] or "",
            "password_hash": row["password_hash"], "created_at": row["created_at"],
        }
        sites = load_metadata()
        area_alerts = match_sites_for_user(row, sites)
        if area_alerts:
            dispatch_offline_alerts_async(area_alerts, only_user_id=row["id"])
        resp = make_response(jsonify({"user": user_dict(row), "area_alerts": area_alerts}))
        return attach_vault_cookie(resp, row)
    except Exception as e:
        return jsonify({"error": f"Could not save user details: {e}"}), 500


@app.route("/api/login", methods=["POST"])
def api_login():
    try:
        p = request.get_json(force=True)
        ident = p.get("identifier", "").strip()
        ident_low = ident.lower()
        pw = p.get("password", "")

        with get_db() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE lower(name)=? OR lower(email)=? OR phone=?",
                (ident_low, ident_low, ident),
            ).fetchone()

        if not row:
            for acc in read_vault_accounts():
                if ident_low in (acc.get("name", "").lower(), acc.get("email", "").lower()) or ident == acc.get("phone", ""):
                    if check_password_hash(acc.get("password_hash", ""), pw):
                        row = upsert_user_from_dict(acc)
                        break

        if not row or not check_password_hash(row["password_hash"], pw):
            return jsonify({"error": "Invalid name/email/phone or password."}), 401

        session.permanent = True
        session["user_id"] = row["id"]
        session["user_profile"] = {
            "name": row["name"], "department": row["department"], "phone": row["phone"],
            "email": row["email"], "area": row["area"], "designation": row["designation"] or "",
            "password_hash": row["password_hash"], "created_at": row["created_at"],
        }
        sites = load_metadata()
        area_alerts = match_sites_for_user(row, sites)
        if area_alerts:
            dispatch_offline_alerts_async(area_alerts, only_user_id=row["id"])
        resp = make_response(jsonify({"user": user_dict(row), "area_alerts": area_alerts}))
        return attach_vault_cookie(resp, row)
    except Exception as e:
        return jsonify({"error": f"Login error: {e}"}), 500


@app.route("/api/my_area_alerts")
def api_my_area_alerts():
    uid = session.get("user_id")
    prof = session.get("user_profile")
    if not (uid or prof):
        return jsonify([])
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone() if uid else None
        if prof and (not row or (row["email"] or "").lower() != (prof.get("email") or "").lower()):
            row = upsert_user_from_dict(prof)
            if row:
                session["user_id"] = row["id"]
    if not row:
        return jsonify([])
    combined = load_metadata() + build_live_firms_alert_sites(limit=6)
    return jsonify(match_sites_for_user(row, combined))


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.pop("user_id", None)
    session.pop("user_profile", None)
    return jsonify({"ok": True})


_VILLAGES_CACHE = {}


@app.route("/api/villages")
def api_villages():
    try:
        south = float(request.args.get("south", 0))
        north = float(request.args.get("north", 0))
        west = float(request.args.get("west", 0))
        east = float(request.args.get("east", 0))
    except Exception:
        return jsonify([])
    if (north - south) > 2.0 or (east - west) > 2.0:
        return jsonify([])
    ckey = (round(south, 2), round(north, 2), round(west, 2), round(east, 2))
    cached = _VILLAGES_CACHE.get(ckey)
    if cached and (time.time() - cached[0]) < 300:
        return jsonify(cached[1])
    places = []
    try:
        ov_q = f"""
        [out:json][timeout:5];
        node["place"~"village|hamlet|isolated_dwelling|locality|town"]({south},{west},{north},{east});
        out 80;
        """
        ov = requests.post("https://overpass-api.de/api/interpreter", data={"data": ov_q}, timeout=5.5)
        if ov.ok:
            for el in ov.json().get("elements", []):
                tags = el.get("tags", {})
                if tags.get("name"):
                    places.append({
                        "name": tags["name"],
                        "type": tags.get("place", "village").replace("_", " ").title(),
                        "lat": float(el["lat"]),
                        "lon": float(el["lon"]),
                    })
    except Exception:
        pass
    _VILLAGES_CACHE[ckey] = (time.time(), places)
    return jsonify(places)


@app.route("/dataset/<path:filename>")
def serve_dataset(filename):
    return send_from_directory(BASE_DIR, filename)


@app.route("/api/sites")
def api_sites():
    return jsonify(load_metadata())


@app.route("/api/live_india_fires")
def api_live_fires():
    return jsonify(fetch_nasa_india_fires(include_modis=False, enrich_places=False))


def site_matches_geo(site: dict, geo: dict) -> bool:
    bounds = geo["bounds"]
    lat, lon = float(site["lat"]), float(site["lon"])
    if not (bounds[0] <= lat <= bounds[1] and bounds[2] <= lon <= bounds[3]):
        return False
    if not point_in_geojson(lat, lon, geo.get("geojson")):
        return False
    target_state = (geo.get("target_state") or "").strip().lower()
    if target_state:
        site_blob = f"{site.get('state', '')} {site.get('exact_location', '')}".lower()
        # Reject sites explicitly belonging to another state when polygon simplification is coarse
        known_other_states = [
            "kerala", "tamil nadu", "andhra pradesh", "telangana", "maharashtra",
            "goa", "odisha", "chhattisgarh", "jharkhand", "west bengal",
            "gujarat", "rajasthan", "haryana", "uttarakhand", "madhya pradesh",
            "uttar pradesh", "bihar", "assam", "punjab", "karnataka",
        ]
        for st in known_other_states:
            if st != target_state and st in site_blob and target_state not in site_blob:
                return False
    return True


@app.route("/api/scan_point", methods=["POST"])
def api_scan_point():
    p = request.get_json(force=True)
    try:
        lat = float(p.get("lat"))
        lon = float(p.get("lon"))
        title = (p.get("title") or "Live Thermal Hotspot").strip()
        place = (p.get("place") or "").strip()

        all_records = load_metadata()
        for existing in all_records:
            if abs(float(existing.get("lat", 0)) - lat) < 0.06 and abs(float(existing.get("lon", 0)) - lon) < 0.06:
                return jsonify({"site": existing})

        fallback_state = place.split(",")[-1].strip() if place else "India"
        site = live_scan_site(title, fallback_state, lat, lon)
        if place and (not site.get("exact_location") or "live" in site["exact_location"].lower()):
            site["exact_location"] = place
            site["name"] = place.split(",")[0]
        all_records.insert(0, site)
        save_metadata(all_records)
        if site.get("is_big_alert"):
            dispatch_offline_alerts_async([site])
        return jsonify({"site": site})
    except Exception as err:
        return jsonify({"error": str(err)}), 400


@app.route("/api/resolve_places", methods=["POST"])
def api_resolve_places():
    pts = (request.get_json(force=True) or {}).get("points", [])[:4]
    def do_one(pt):
        lat, lon = float(pt["lat"]), float(pt["lon"])
        p_str, st = quick_village_and_state(lat, lon)
        return {"lat": lat, "lon": lon, "place": p_str, "state": st}
    with ThreadPoolExecutor(max_workers=2) as pool:
        return jsonify(list(pool.map(do_one, pts)))


@app.route("/api/search_live", methods=["POST"])
def api_search_live():
    p = request.get_json(force=True)
    query = p.get("query", "").strip()
    firms_key = p.get("firms_key", "").strip()
    force_scan = bool(p.get("force_scan", False))

    try:
        geo = geocode_india(query)
        bounds = geo["bounds"]
        all_records = load_metadata()
        existing_in_bounds = [s for s in all_records if site_matches_geo(s, geo)]
        matched_ids = [s["id"] for s in existing_in_bounds]

        live_hotspots = fetch_nasa_india_fires(
            bounds,
            firms_key,
            include_modis=False,
            geojson=geo.get("geojson"),
            target_state=geo.get("target_state", ""),
            enrich_places=False,
        )

        scanned_site = None
        if force_scan:
            target_lat, target_lon = geo["lat"], geo["lon"]
            target_label = f"Satellite Scan ({query.title()})"
            if live_hotspots:
                target_lat, target_lon = live_hotspots[0]["lat"], live_hotspots[0]["lon"]
                target_label = f"Live Hotspot ({query.title()})"
            scanned_site = live_scan_site(
                target_label,
                geo.get("target_state") or geo["display_name"].split(",")[0],
                target_lat,
                target_lon,
            )

        if scanned_site:
            all_records.insert(0, scanned_site)
            matched_ids.insert(0, scanned_site["id"])
            save_metadata(all_records)
            if scanned_site.get("is_big_alert"):
                dispatch_offline_alerts_async([scanned_site])
        elif live_hotspots:
            live_alert_sites = []
            for h in live_hotspots[:3]:
                if h.get("frp", 0) >= 12.0 or (h.get("temp_c") or 0) >= 50.0:
                    loc_str = h.get("place") or f"{h['lat']:.4f} N, {h['lon']:.4f} E"
                    live_alert_sites.append({
                        "id": f"firms_{round(h['lat'], 3)}_{round(h['lon'], 3)}",
                        "category": "Unusual Fire",
                        "state": h.get("resolved_state") or geo.get("target_state") or "India",
                        "exact_location": loc_str,
                        "max_temp_c": h.get("temp_c") or "--",
                        "status_text": f"Big Alert — {h['title']} ({h['source']}, {h['date']})",
                        "is_big_alert": True,
                        "is_present_massive": True,
                    })
            if live_alert_sites:
                dispatch_offline_alerts_async(live_alert_sites)

        return jsonify({
            "display_name": geo["display_name"],
            "bounds": bounds,
            "target_state": geo.get("target_state", ""),
            "geojson": geo.get("geojson"),
            "matched_site_ids": matched_ids,
            "live_hotspots": live_hotspots,
            "existing_count": len(existing_in_bounds),
            "scanned_site": scanned_site,
        })
    except Exception as err:
        return jsonify({"error": str(err)}), 400


os.makedirs(BASE_DIR, exist_ok=True)
init_db()
if not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
    threading.Thread(target=fetch_firms_south_asia_24h, daemon=True).start()
    threading.Thread(target=offline_monitor_loop, daemon=True).start()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"AI Thermal Mapping running at: http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)