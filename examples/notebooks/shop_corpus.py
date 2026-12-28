"""The data both tutorial notebooks use: the help centre of Kola Market, a (fictional) online shop in Lagos.

``write_corpus(folder)`` writes it as real files of every kind Orqestra reads: Markdown policies (English, Yoruba and
Hausa), a product CSV, an FAQ in JSON, support tickets in JSON Lines, an HTML seller guide, a two-page PDF manual, a
Python checkout module and a support-call transcript that changes topic. ``QUERIES`` are the questions both notebooks
ask, each with the source that should answer it, so results can be compared and checked.

Nothing here depends on LangChain; the LangChain notebook imports this file so it uses exactly the same data.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

POLICIES: dict[str, str] = {
    "policies/refunds.md": """# Refunds and returns

Kola Market accepts returns within 14 days of delivery for most items. Keep the receipt or the order number.

## Damaged or faulty items

If an item arrives damaged or stops working within 14 days, we replace it free of charge or refund it in full,
including the delivery fee. Send a photo of the damage through the app or to help@kolamarket.ng. We collect the
item from your address at no cost.

## Change of mind

Unopened items in their original packaging can be returned within 7 days. A restocking fee of NGN 1,500 applies,
and the customer pays the return delivery.

## Items we cannot take back

Perishable food, underwear, opened cosmetics and gift cards cannot be returned unless they arrive damaged.

## How refunds are paid

Refunds go back to the original payment method within 5 working days: cards through Paystack, bank transfers to the
same account, and mobile money to the same wallet. Pay-on-delivery orders are refunded by bank transfer.
""",
    "policies/delivery.md": """# Delivery

## Lagos

Orders placed before 2 pm are delivered the next working day anywhere in Lagos. Delivery costs NGN 1,200, and it is
free for orders above NGN 30,000.

## Abuja, Ibadan and Port Harcourt

Delivery takes 2 to 3 working days and costs NGN 2,500.

## Other states

Delivery to other states takes 3 to 5 working days through our partner couriers and costs NGN 3,500. Remote areas
may take up to 7 days.

## Pickup points

You can collect orders for free from our pickup points in Ikeja, Lekki and Yaba. We keep a parcel for 5 days.
""",
    "policies/payments.md": """# Paying for your order

We accept cards (Visa, Mastercard and Verve) through Paystack, bank transfers, USSD and mobile money.

## USSD

Dial *737# (GTBank), *894# (First Bank) or *901# (Access Bank) and follow the prompts with the payment code shown at
checkout. USSD works on any phone and needs no internet.

## Pay on delivery

Pay on delivery is available in Lagos and Abuja for orders up to NGN 50,000. Above that amount, pay online before
dispatch. The rider accepts cash or a transfer.

## Kenya store

On our Nairobi store, customers pay with M-Pesa. Prices there are in Kenyan shillings.
""",
    "policies/warranty.md": """# Warranty

Electronics and kitchen appliances carry the manufacturer's warranty, between 6 and 24 months; the product page
shows the exact period. A warranty claim needs the order number and the serial number.

## What the warranty does not cover

Damage from power surges, water, or dropping the item is not covered. We recommend a surge protector for blenders,
fridges and televisions, because of unstable power supply.
""",
    "policies/refunds-yo.md": """# Ìsanpadà àti dídá ọjà padà

Ẹ lè dá ọjà padà láàrin ọjọ́ mẹ́rìnlá lẹ́yìn tí ó dé ọ̀dọ̀ yín. Tí ọjà bá bàjẹ́ nígbà tí ó dé, a ó pààrọ̀ rẹ̀ lọ́fẹ̀ẹ́
tàbí kí a dá owó yín padà ní kíkún. Ìsanpadà máa ń dé láàrin ọjọ́ iṣẹ́ márùn-ún.
""",
    "policies/delivery-ha.md": """# Isar da kaya

A Legas, ana isar da oda washegari idan an yi oda kafin karfe biyu na rana. Zuwa Abuja da Kano, isarwa tana ɗaukar
kwanaki biyu zuwa uku. Ana iya biyan kuɗi lokacin da kaya ya iso a Legas da Abuja.
""",
}

FAQ: list[dict[str, str]] = [
    {"question": "Do you deliver on Sundays?", "answer": "Only in Lagos, for orders placed before Saturday 2 pm."},
    {"question": "Can I change my delivery address?", "answer": "Yes, until the order is dispatched. Change it in the app under My orders."},
    {"question": "Why was my card declined?", "answer": "Usually because of a daily limit set by your bank. Try USSD or a bank transfer instead."},
    {"question": "Do you sell generators?", "answer": "Yes: petrol and inverter generators from 1 kVA to 7.5 kVA, with a 12-month warranty."},
]

PRODUCTS: list[dict[str, object]] = [
    {"sku": "KM-BL-200", "name": "Binatone 1.5L blender", "category": "kitchen", "price_ngn": 38500, "stock": 42, "warranty_months": 12},
    {"sku": "KM-RF-310", "name": "Hisense 310L double-door fridge", "category": "appliances", "price_ngn": 465000, "stock": 6, "warranty_months": 24},
    {"sku": "KM-GN-35", "name": "Elepaq 3.5 kVA petrol generator", "category": "power", "price_ngn": 289000, "stock": 15, "warranty_months": 12},
    {"sku": "KM-IV-15", "name": "Felicity 1.5 kVA inverter", "category": "power", "price_ngn": 210000, "stock": 9, "warranty_months": 18},
    {"sku": "KM-RC-5", "name": "Mama's Pride long-grain rice, 50 kg", "category": "food", "price_ngn": 82000, "stock": 120, "warranty_months": 0},
    {"sku": "KM-PH-A15", "name": "Tecno Spark 20 smartphone", "category": "phones", "price_ngn": 189000, "stock": 33, "warranty_months": 12},
]

TICKETS: list[dict[str, object]] = [
    {"ticket": "T-1041", "order": "ORD-20931", "status": "open", "summary": "Blender arrived with a cracked jar; customer wants a replacement."},
    {"ticket": "T-1042", "order": "ORD-20977", "status": "closed", "summary": "Fridge delivered to Ikeja two days late; delivery fee refunded."},
    {"ticket": "T-1043", "order": "ORD-21005", "status": "open", "summary": "Generator will not start after the first week; warranty claim started."},
    {"ticket": "T-1044", "order": "ORD-21018", "status": "open", "summary": "Customer paid by USSD twice for one order; one payment to refund."},
]

SELLER_GUIDE_HTML = """<!doctype html>
<html><head><title>Selling on Kola Market</title><script>trackVisit();</script></head>
<body>
<nav><a href="/">Home</a> | <a href="/sell">Sell</a></nav>
<main>
<h1>Selling on Kola Market</h1>
<p>Any registered business in Nigeria can sell on Kola Market. You need a CAC registration number, a bank account in
the business name, and a valid ID for the owner.</p>
<h2>Fees</h2>
<p>We charge a commission of 8% on each sale, and NGN 300 per order for payment processing. There is no monthly fee.</p>
<h2>Payouts</h2>
<p>Sellers are paid every Tuesday for orders delivered the week before, by bank transfer.</p>
</main>
<footer>&copy; Kola Market</footer>
</body></html>
"""

MANUAL_PAGES: list[list[str]] = [
    [
        "Binatone 1.5L Blender - User manual",
        "Safety: unplug the blender before cleaning the blades.",
        "Never run it empty or for more than 60 seconds at a time.",
    ],
    [
        "Troubleshooting",
        "If the motor stops, it has overheated: wait 20 minutes.",
        "Error light blinking: the jar is not locked in place.",
    ],
]

CHECKOUT_PY = '''"""Checkout: prices, delivery fees and payment choices for an order."""

from dataclasses import dataclass

FREE_DELIVERY_FROM = 30_000
PAY_ON_DELIVERY_LIMIT = 50_000


@dataclass
class Order:
    city: str
    total_ngn: int


def delivery_fee(order: Order) -> int:
    """Delivery fee in naira: free in Lagos above NGN 30,000."""
    if order.city == "Lagos":
        return 0 if order.total_ngn >= FREE_DELIVERY_FROM else 1_200
    if order.city in {"Abuja", "Ibadan", "Port Harcourt"}:
        return 2_500
    return 3_500


class PaymentOptions:
    """Which ways to pay an order allows."""

    def __init__(self, order: Order) -> None:
        self.order = order

    def pay_on_delivery(self) -> bool:
        """Only in Lagos and Abuja, and only up to the limit."""
        return self.order.city in {"Lagos", "Abuja"} and self.order.total_ngn <= PAY_ON_DELIVERY_LIMIT

    def methods(self) -> list[str]:
        methods = ["card", "transfer", "ussd"]
        if self.pay_on_delivery():
            methods.append("pay_on_delivery")
        return methods
'''

TRANSCRIPT = (
    "Agent: Good morning, Kola Market support, this is Chioma. "
    "Customer: Hello, I ordered a fridge last week and it has not arrived. "
    "Agent: I am sorry about that. The courier shows your fridge left our Ikeja warehouse on Monday. "
    "Delivery to Ibadan takes two to three working days, so it should reach you tomorrow. "
    "Customer: Okay, thank you. I also want to ask about paying for my next order. "
    "My card was declined twice yesterday. "
    "Agent: Card declines usually come from a daily limit set by your bank. "
    "You can pay with USSD instead by dialling the code for your bank, or make a bank transfer. "
    "Customer: Good, I will use USSD. One more thing, I want to sell my own shea butter on your site. "
    "Agent: Wonderful. To sell on Kola Market you need a CAC registration number and a business bank account. "
    "We charge eight percent commission per sale and pay sellers every Tuesday. "
    "Customer: That sounds fair. Thank you for your help. "
    "Agent: You are welcome. Have a lovely day."
)

#: The questions both notebooks ask, with the source that should come first and why.
QUERIES: list[dict[str, str]] = [
    {"query": "Can I return a blender that arrived broken?", "expect": "policies/refunds.md", "kind": "meaning"},
    {"query": "How long does delivery to Abuja take?", "expect": "policies/delivery.md", "kind": "meaning"},
    {"query": "Is pay on delivery possible for an order of 80,000 naira?", "expect": "policies/payments.md", "kind": "meaning"},
    {"query": "ORD-20931", "expect": "tickets.jsonl", "kind": "exact code"},
    {"query": "*737#", "expect": "policies/payments.md", "kind": "exact code"},
    {"query": "ìsanpadà ọjà", "expect": "policies/refunds-yo.md", "kind": "Yoruba words"},
    {"query": "What does the warranty not cover?", "expect": "policies/warranty.md", "kind": "meaning"},
]


def _pdf(pages: list[list[str]]) -> bytes:
    """A small valid PDF, one text line per entry, written by hand (no PDF library needed)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []

    for lines in pages:
        escaped = [line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines]
        body = " ".join(f"({line}) Tj T*" for line in escaped)
        stream = f"BT /F1 11 Tf 14 TL 30 180 Td {body} ET".encode("latin-1")
        content_id = len(objects) + 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 420 220] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {content_id + 1} 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode('latin-1')}\nendstream")
        objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        kids.append(f"{content_id - 1} 0 R")

    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    out = bytearray(b"%PDF-1.4\n")
    offsets = []

    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")

    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()

    return bytes(out)


def write_corpus(folder: str | os.PathLike[str]) -> Path:
    """Write every file of the help centre into ``folder`` (created if needed) and return its path."""
    root = Path(folder)

    for relative, text in POLICIES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    (root / "faq.json").write_text(json.dumps(FAQ, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    with (root / "products.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PRODUCTS[0]))
        writer.writeheader()
        writer.writerows(PRODUCTS)

    (root / "tickets.jsonl").write_text("\n".join(json.dumps(t) for t in TICKETS) + "\n", encoding="utf-8", newline="\n")
    (root / "seller-guide.html").write_text(SELLER_GUIDE_HTML, encoding="utf-8", newline="\n")
    (root / "blender-manual.pdf").write_bytes(_pdf(MANUAL_PAGES))
    (root / "code").mkdir(exist_ok=True)
    (root / "code" / "checkout.py").write_text(CHECKOUT_PY, encoding="utf-8", newline="\n")
    (root / "calls").mkdir(exist_ok=True)
    (root / "calls" / "call-0412.txt").write_text(TRANSCRIPT, encoding="utf-8", newline="\n")
    (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)  # not a readable kind: reported, not lost

    return root


def product_text(product: dict[str, object]) -> str:
    """One product as a sentence, for embedding."""
    warranty = f"{product['warranty_months']}-month warranty" if product["warranty_months"] else "no warranty"
    return f"{product['name']} ({product['category']}), NGN {product['price_ngn']:,}, {product['stock']} in stock, {warranty}."
