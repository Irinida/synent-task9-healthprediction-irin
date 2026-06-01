"""
src/recommendation_engine.py
------------------------------
Personalised health recommendations based on abnormal parameters.
"""

from typing import Dict, List


# ── Static knowledge base ──────────────────────────────────────────────────────
RECOMMENDATIONS = {
    "hemoglobin_low": {
        "summary": "Low Haemoglobin (possible Anaemia)",
        "diet":    ["Increase iron-rich foods: spinach, lentils, red meat, tofu",
                    "Pair iron sources with Vitamin C (oranges, bell peppers) to boost absorption",
                    "Add folate-rich foods: broccoli, avocado, fortified cereals"],
        "lifestyle": ["Avoid tea/coffee immediately after meals (inhibits iron absorption)",
                      "Discuss iron supplement options with your physician"],
        "urgency": "moderate",
    },
    "rbc_count_low": {
        "summary": "Low RBC Count",
        "diet":    ["Iron and B12-rich foods: eggs, liver, dairy, fortified cereals",
                    "Folic acid sources: leafy greens, beans, nuts"],
        "lifestyle": ["Consult a haematologist if persistently low",
                      "Avoid smoking — it impairs RBC production"],
        "urgency": "moderate",
    },
    "glucose_high": {
        "summary": "High Blood Glucose (Diabetes risk)",
        "diet":    ["Reduce refined sugars and white carbohydrates",
                    "Increase dietary fibre: oats, legumes, vegetables",
                    "Limit sweetened beverages; choose water or unsweetened drinks"],
        "lifestyle": ["30 minutes of moderate exercise daily",
                      "Monitor post-meal glucose levels",
                      "Schedule an HbA1c test for long-term control assessment"],
        "urgency": "high",
    },
    "creatinine_high": {
        "summary": "Elevated Creatinine (Kidney stress indicator)",
        "diet":    ["Reduce high-protein intake (especially red meat)",
                    "Stay well hydrated — aim for 2–3 litres of water daily",
                    "Limit sodium and processed foods"],
        "lifestyle": ["Avoid NSAIDs (ibuprofen etc.) without medical advice",
                      "Consult a nephrologist for further evaluation"],
        "urgency": "high",
    },
    "blood_urea_high": {
        "summary": "High Blood Urea (Kidney function concern)",
        "diet":    ["Lower dietary protein intake",
                    "Increase water intake",
                    "Restrict phosphorus-rich foods: dairy, nuts, processed meats"],
        "lifestyle": ["Physician review and possible kidney function panel",
                      "Avoid dehydration and excessive exercise"],
        "urgency": "high",
    },
    "albumin_high": {
        "summary": "Albumin Present in Urine (Kidney leakage)",
        "diet":    ["Reduce salt intake to lower blood pressure",
                    "Adopt a low-protein, kidney-friendly diet"],
        "lifestyle": ["Regular blood pressure monitoring",
                      "Discuss ACE inhibitor / ARB therapy with your doctor"],
        "urgency": "high",
    },
    "wbc_high": {
        "summary": "Elevated WBC (Possible infection or inflammation)",
        "diet":    ["Anti-inflammatory foods: turmeric, ginger, berries, fatty fish",
                    "Probiotic foods to support immune health"],
        "lifestyle": ["Identify and treat underlying infection",
                      "Rest and adequate sleep support immune recovery"],
        "urgency": "moderate",
    },
    "wbc_low": {
        "summary": "Low WBC (Immune suppression risk)",
        "diet":    ["Zinc-rich foods: pumpkin seeds, chickpeas, oysters",
                    "Vitamin C and E for immune support"],
        "lifestyle": ["Practise good hand hygiene to prevent infections",
                      "Haematology referral if WBC is persistently low"],
        "urgency": "high",
    },
    "blood_pressure_high": {
        "summary": "High Blood Pressure",
        "diet":    ["DASH diet: fruits, vegetables, low-fat dairy, whole grains",
                    "Reduce sodium to < 2300 mg/day",
                    "Limit caffeine and alcohol"],
        "lifestyle": ["Regular aerobic exercise",
                      "Stress management: meditation, yoga",
                      "Monitor BP daily if consistently elevated"],
        "urgency": "high",
    },
    "sugar_high": {
        "summary": "Urine Sugar Detected",
        "diet":    ["Avoid sugary foods and drinks",
                    "Choose low-glycaemic index foods"],
        "lifestyle": ["Fasting and post-prandial glucose tests recommended",
                      "Consult a physician promptly"],
        "urgency": "high",
    },
}

GENERAL_HEALTHY = {
    "summary": "All parameters within normal range",
    "diet":    ["Maintain a balanced diet rich in vegetables, whole grains, lean proteins",
                "Limit ultra-processed food and added sugars",
                "Stay well hydrated"],
    "lifestyle": ["Exercise at least 150 min/week",
                  "Get 7–9 hours of quality sleep",
                  "Schedule annual blood work for monitoring"],
    "urgency": "none",
}


# ── Public API ─────────────────────────────────────────────────────────────────

def get_recommendations(flags: Dict[str, str]) -> List[Dict]:
    """
    Given an abnormality flags dict from health_risk.flag_abnormal(),
    return a ranked list of recommendation dicts.

    Each dict has: summary, diet, lifestyle, urgency, parameter.
    """
    recs = []
    for param, direction in flags.items():
        if direction == "normal":
            continue
        key = f"{param}_{direction}"
        if key in RECOMMENDATIONS:
            rec = RECOMMENDATIONS[key].copy()
            rec["parameter"] = param
            rec["direction"] = direction
            recs.append(rec)

    # Sort by urgency: high → moderate → low
    urgency_order = {"high": 0, "moderate": 1, "low": 2, "none": 3}
    recs.sort(key=lambda r: urgency_order.get(r["urgency"], 3))

    if not recs:
        recs.append({**GENERAL_HEALTHY, "parameter": "all", "direction": "normal"})

    return recs


def format_report(flags: Dict[str, str],
                  risks: Dict,
                  score: int,
                  category: str) -> str:
    """
    Return a human-readable plain-text health summary.
    """
    lines = [
        "=" * 60,
        "        PERSONAL HEALTH REPORT (Educational Only)",
        "=" * 60,
        f"\n🏥 Overall Health Score : {score}/100  —  {category}\n",
        "─" * 60,
        "DISEASE RISK ASSESSMENT",
        "─" * 60,
    ]

    for disease, info in risks.items():
        pct = info["risk_pct"]
        flag = "⚠️" if info["is_risk"] else "✅"
        lines.append(f"  {flag} {disease:<30} {pct:>3}% risk")

    lines += [
        "\n" + "─" * 60,
        "ABNORMAL PARAMETERS",
        "─" * 60,
    ]
    abnormal = {k: v for k, v in flags.items() if v != "normal"}
    if abnormal:
        for param, direction in abnormal.items():
            arrow = "▲" if direction == "high" else "▼"
            lines.append(f"  {arrow} {param.replace('_', ' ').title()} — {direction.upper()}")
    else:
        lines.append("  All checked parameters within normal range.")

    lines += [
        "\n" + "─" * 60,
        "PERSONALISED RECOMMENDATIONS",
        "─" * 60,
    ]
    for rec in get_recommendations(flags):
        lines.append(f"\n  📌 {rec['summary']}")
        lines.append("  Diet:")
        for item in rec["diet"]:
            lines.append(f"    • {item}")
        lines.append("  Lifestyle:")
        for item in rec["lifestyle"]:
            lines.append(f"    • {item}")

    lines += [
        "\n" + "=" * 60,
        "⚕️  DISCLAIMER: For educational purposes only.",
        "    Always consult a qualified medical professional.",
        "=" * 60,
    ]
    return "\n".join(lines)
