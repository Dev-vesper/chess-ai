# play — بازی و تحلیل با MLP prior

این پکیج فقط چرخه‌ی بازی/تحلیل تعاملی را نگه می‌دارد. بارگذاری مدل در `policy/` و جست‌وجو در `engine/` است.

## فایل‌ها
- `play.py` — CLI (self-play / human / fen)
- `web_server.py` — وب‌سرور استاندارد پایتون (بدون فریم‌ورک) + API JSON برای رابط وب
- `web/` — رابط تک‌صفحه‌ای (`index.html`, `style.css`, `app.js`, `favicon.svg`)
- `web_selftest.py` — تست سرتاسری API وب‌سرور (بدون نیاز به مرورگر)

## اجرا

```bash
# تحلیل موقعیت
python -m play.play --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --depth 3

# self-play
python -m play.play --self-play --depth 3 --games 1

# بازی با انسان
python -m play.play --human white --depth 3
python -m play.play --human black --depth 3

# رابط وب (بازی در مرورگر)
python -m play.web_server --open              # http://127.0.0.1:8000/
python -m play.web_server --host 0.0.0.0      # دسترسی از دستگاه‌های دیگر شبکه
python -m play.web_selftest                   # تست API
```

API: `POST /api/new`، `POST /api/move`، `POST /api/engine`، `POST /api/undo`، `POST /api/settings`، `GET /api/state?id=...`، `GET /api/health`. آیکون مهره‌ها (cburnett) از CDN جی‌اس‌دلیور بارگذاری می‌شود و در صورت قطع بودن اینترنت، به گلیف یونیکد برمی‌گردد.
