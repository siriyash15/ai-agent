"""Multilingual Twiggy Genie Agent orchestrating NLP, MCP tools, and multi-turn context."""

from __future__ import annotations

import logging
import re
import secrets
from typing import Any, Optional

from .db import db_manager
from .mcp_server import execute_mcp_tool
from .multilingual_nlp import MultilingualProcessor, ResponseLocalizer

logger = logging.getLogger("twiggy_genie.agent")

_DISH_SYNONYMS: dict[str, str] = {
    "panner": "paneer",
    "పనీర్": "paneer",
    "पनीर": "paneer",
    "பன்னீர்": "paneer",
    "ಪನೀರ್": "paneer",
    "biriyani": "biryani",
    "బిర్యానీ": "biryani",
    "बिरयानी": "biryani",
    "பிரியாணி": "biryani",
    "ಬಿರಿಯಾನಿ": "biryani",
    "దోసె": "dosa",
    "దోశ": "dosa",
    "डोसा": "dosa",
    "ఇడ్లీ": "idli",
    "इडली": "idli",
    "వెజ్": "veg",
    "वेज": "veg",
    "చికెన్": "chicken",
    "चिकन": "chicken",
}


def _normalize_for_dish_match(text: str) -> set[str]:
    low = text.lower()
    for src, dst in _DISH_SYNONYMS.items():
        low = low.replace(src, f" {dst} ")
    return set(re.findall(r"[a-z0-9]+", low))


class GenieAgent:
    """Single unified agent for all languages, using the 8 MCP tools."""

    def __init__(self) -> None:
        self.nlp = MultilingualProcessor()
        self.localizer = ResponseLocalizer()

    def _get_session(self, user_id: str, session_id: Optional[str]) -> dict[str, Any]:
        sid = session_id or f"sess_{secrets.token_hex(6)}"
        col = db_manager.collection("sessions")
        sess = col.find_one({"session_id": sid, "user_id": user_id})
        if not sess:
            sess = {
                "session_id": sid,
                "user_id": user_id,
                "preferred_language": "en",
                "last_recommendations": [],
                "last_dish": None,
                "last_restaurant_id": None,
                "last_confirmation_id": None,
                "last_order_id": None,
                "last_constraints": {},
                "history": [],
            }
            col.insert_one(sess)
        return sess

    def _save_session(self, sess: dict[str, Any]) -> None:
        db_manager.collection("sessions").replace_one(
            {"session_id": sess["session_id"], "user_id": sess["user_id"]},
            sess,
            upsert=True,
        )

    @staticmethod
    def _match_dish_from_message(message: str, recs: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if not recs:
            return None
        msg_tokens = _normalize_for_dish_match(message)
        best: Optional[dict[str, Any]] = None
        best_score = 0
        for rec in recs:
            dish_tokens = _normalize_for_dish_match(rec["dish_name"])
            overlap = len(msg_tokens & dish_tokens)
            if overlap > best_score:
                best_score = overlap
                best = rec
        return best if best_score > 0 else None

    def handle_message(
        self,
        user_profile: dict[str, Any],
        message: str,
        session_id: Optional[str] = None,
        explicit_language: Optional[str] = None,
        confirmation_id: Optional[str] = None,
        high_value_confirmed: bool = False,
    ) -> dict[str, Any]:
        user_id = user_profile["user_id"]
        sess = self._get_session(user_id, session_id)
        request_id = f"req_{secrets.token_hex(6)}"

        parsed = self.nlp.extract(message, explicit_language=explicit_language)
        detected_lang = parsed["detected_language"]
        logger.info(
            "stage=nlp_extracted user=%s detected_lang=%s intent=%s constraints=%s",
            user_id,
            detected_lang,
            parsed["intent"],
            parsed["constraints"],
        )

        if explicit_language and explicit_language != "auto":
            resp_lang = explicit_language
        elif detected_lang != "en" or sess.get("preferred_language") == "en":
            resp_lang = detected_lang
        else:
            resp_lang = "en"

        sess["preferred_language"] = resp_lang
        intent = parsed["intent"]
        constraints = parsed["constraints"]

        # Resolve ambiguous "yes" strictly from pending state
        if intent == "confirm_pending":
            if sess.get("last_confirmation_id"):
                intent = "place_order"
            elif sess.get("last_dish") or sess.get("last_recommendations"):
                intent = "add_or_update_cart"
            else:
                intent = "clarify_yes"

        tool_calls: list[dict[str, Any]] = []
        recommended_dishes: list[dict[str, Any]] = []
        comparison_groups: list[dict[str, Any]] = []
        safety_warnings: list[str] = []
        pending_confirmation: Optional[dict[str, Any]] = None
        requires_high_value = False
        reply = ""

        def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            res = execute_mcp_tool(name, args, user_profile)
            dish_ids = [
                d["id"]
                for r in res.get("restaurants", [])
                for d in r.get("matching_dishes", [])
            ][:10]
            logger.info(
                "stage=mcp_executed request_id=%s user=%s tool=%s args=%s returned_dish_ids=%s error=%s",
                request_id,
                user_id,
                name,
                args,
                dish_ids,
                "error" in res,
            )
            tool_calls.append({"tool": name, "arguments": args, "result": res})
            return res

        if intent == "clarify_yes":
            reply = "Please search for a dish or preview an order first before confirming."

        elif intent == "view_cart":
            cart = call_tool("view_cart", {})
            if not cart.get("items"):
                reply = self.localizer.format(resp_lang, "cart_empty")
            else:
                items_str = ", ".join(f"{i['quantity']}x {i['dish_name']}" for i in cart["items"])
                reply = self.localizer.format(
                    resp_lang,
                    "cart_summary",
                    items=items_str,
                    rest=cart.get("restaurant_name", ""),
                    total=cart["total"],
                )

        elif intent == "preview_order":
            prev = call_tool("preview_order", {})
            if "error" in prev:
                reply = self.localizer.format(resp_lang, "error", err=prev["error"])
            else:
                sess["last_confirmation_id"] = prev["confirmation_id"]
                pending_confirmation = prev
                requires_high_value = bool(prev.get("requires_high_value_confirmation"))
                reply = self.localizer.format(
                    resp_lang,
                    "preview",
                    total=prev["summary"]["total"],
                    eta=prev["eta_minutes"],
                    cid=prev["confirmation_id"],
                )
                if requires_high_value:
                    reply += " " + self.localizer.format(resp_lang, "high_value", total=prev["summary"]["total"])

        elif intent == "place_order":
            cid = confirmation_id or sess.get("last_confirmation_id") or ""
            if not cid:
                # Never place without preview_order confirmation; generate preview and ask for approval
                prev = call_tool("preview_order", {})
                if "error" in prev:
                    reply = self.localizer.format(resp_lang, "error", err=prev["error"])
                else:
                    sess["last_confirmation_id"] = prev["confirmation_id"]
                    pending_confirmation = prev
                    requires_high_value = bool(prev.get("requires_high_value_confirmation"))
                    reply = self.localizer.format(
                        resp_lang,
                        "preview",
                        total=prev["summary"]["total"],
                        eta=prev["eta_minutes"],
                        cid=prev["confirmation_id"],
                    )
            else:
                placed = call_tool(
                    "place_order",
                    {
                        "confirmation_id": cid,
                        "user_approved": True,
                        "high_value_confirmed": high_value_confirmed,
                    },
                )
                if "error" in placed:
                    if placed.get("code") == "HIGH_VALUE_CONFIRMATION_REQUIRED":
                        requires_high_value = True
                    reply = self.localizer.format(resp_lang, "error", err=placed["error"])
                else:
                    sess["last_order_id"] = placed["order_id"]
                    sess["last_confirmation_id"] = None
                    reply = self.localizer.format(
                        resp_lang,
                        "placed",
                        oid=placed["order_id"],
                        status=placed["status"],
                        eta=placed["eta_minutes"],
                    )

        elif intent == "track_order":
            oid = sess.get("last_order_id")
            if not oid:
                reply = self.localizer.format(resp_lang, "error", err="No recent order found.")
            else:
                tr = call_tool("track_order", {"order_id": oid})
                if "error" in tr:
                    reply = self.localizer.format(resp_lang, "error", err=tr["error"])
                else:
                    reply = self.localizer.format(
                        resp_lang,
                        "tracked",
                        oid=tr["order_id"],
                        status=tr["status"],
                        eta=tr["eta_minutes"],
                    )

        elif intent == "cancel_order":
            oid = sess.get("last_order_id")
            if not oid:
                reply = self.localizer.format(resp_lang, "error", err="No recent order found.")
            else:
                ca = call_tool("cancel_order", {"order_id": oid})
                if "error" in ca:
                    reply = self.localizer.format(resp_lang, "error", err=ca["error"])
                else:
                    reply = self.localizer.format(resp_lang, "cancelled", oid=ca["order_id"])

        elif intent == "clear_cart":
            cart_now = call_tool("view_cart", {})
            for item in cart_now.get("items", []):
                call_tool("add_to_cart", {"dish_id": item["dish_id"], "quantity": -item["quantity"]})
            verified = call_tool("view_cart", {})
            reply = self.localizer.format(resp_lang, "cart_empty") if not verified.get("items") else self.localizer.format(resp_lang, "error", err="Could not clear cart.")

        elif intent == "remove_from_cart":
            cart_now = call_tool("view_cart", {})
            target_dish = self._match_dish_from_message(message, cart_now.get("items", [])) or sess.get("last_dish")
            if not target_dish and cart_now.get("items"):
                target_dish = cart_now["items"][-1]
            if not target_dish:
                reply = self.localizer.format(resp_lang, "cart_empty")
            else:
                qty_in_cart = next(
                    (i["quantity"] for i in cart_now.get("items", []) if i["dish_id"] == target_dish["dish_id"]),
                    0,
                )
                if qty_in_cart <= 0:
                    reply = self.localizer.format(resp_lang, "cart_empty")
                else:
                    req_qty = constraints.get("quantity")
                    remove_qty = min(int(req_qty), qty_in_cart) if req_qty else qty_in_cart
                    res = call_tool("add_to_cart", {"dish_id": target_dish["dish_id"], "quantity": -remove_qty})
                    if "error" in res:
                        reply = self.localizer.format(resp_lang, "error", err=res["error"])
                    else:
                        verified_cart = call_tool("view_cart", {})
                        reply = self.localizer.format(resp_lang, "cart_empty") if not verified_cart.get("items") else self.localizer.format(
                            resp_lang,
                            "cart_summary",
                            items=", ".join(f"{i['quantity']}x {i['dish_name']}" for i in verified_cart["items"]),
                            rest=verified_cart.get("restaurant_name", ""),
                            total=verified_cart["total"],
                        )

        elif intent == "add_or_update_cart":
            qty = int(constraints.get("quantity", 1))
            food_kw = constraints.get("food_item")
            target_dish = self._match_dish_from_message(message, sess.get("last_recommendations", []))

            if not target_dish and not food_kw:
                target_dish = sess.get("last_dish") or (
                    sess["last_recommendations"][0] if sess.get("last_recommendations") else None
                )

            if not target_dish:
                search_res = call_tool(
                    "search_restaurants",
                    {
                        "query": food_kw,
                        "diet": constraints.get("diet") or user_profile.get("diet"),
                        "max_price": constraints.get("budget"),
                        "excluded_allergens": constraints.get("excluded_allergens"),
                    },
                )
                candidates: list[dict[str, Any]] = []
                for r in search_res.get("restaurants", []):
                    if r.get("is_open") and r.get("matching_dishes"):
                        for d in r["matching_dishes"]:
                            candidates.append(
                                {
                                    "dish_id": d["id"],
                                    "dish_name": d["name"],
                                    "restaurant_id": r["id"],
                                    "restaurant_name": r["name"],
                                    "price": d["price"],
                                }
                            )
                target_dish = self._match_dish_from_message(message, candidates) or (candidates[0] if candidates else None)

            if not target_dish:
                reply = self.localizer.format(resp_lang, "no_results")
            else:
                cart_now = call_tool("view_cart", {})
                existing_qty = next(
                    (i["quantity"] for i in cart_now.get("items", []) if i["dish_id"] == target_dish["dish_id"]),
                    0,
                )
                add_qty = qty
                if (parsed.get("is_absolute_quantity") or "make it" in message.lower() or "update" in message.lower()) and existing_qty > 0:
                    add_qty = qty - existing_qty

                added = call_tool(
                    "add_to_cart",
                    {
                        "dish_id": target_dish["dish_id"],
                        "restaurant_id": target_dish["restaurant_id"],
                        "quantity": add_qty,
                        "extra_excluded_allergens": constraints.get("excluded_allergens", []),
                    },
                )
                if "error" in added:
                    reply = self.localizer.format(resp_lang, "error", err=added["error"])
                else:
                    verified_cart = call_tool("view_cart", {})
                    sess["last_dish"] = target_dish
                    sess["last_restaurant_id"] = target_dish["restaurant_id"]
                    reply = self.localizer.format(
                        resp_lang,
                        "added",
                        qty=add_qty,
                        dish=target_dish["dish_name"],
                        rest=target_dish["restaurant_name"],
                        subtotal=verified_cart["subtotal"],
                    )

        else:
            # search_and_order: NEVER reuse stale food_item/protein/category unless explicit refinement!
            prev_constraints = dict(sess.get("last_constraints", {}))
            if parsed.get("is_refinement") and not constraints.get("food_item"):
                merged_constraints = prev_constraints
                for k, v in constraints.items():
                    if v is not None:
                        merged_constraints[k] = v
            else:
                merged_constraints = dict(constraints)
            sess["last_constraints"] = merged_constraints

            search_args: dict[str, Any] = {
                "diet": merged_constraints.get("diet"),
                "max_price": merged_constraints.get("budget"),
                "spice_level": merged_constraints.get("spice_level"),
                "query": merged_constraints.get("food_item"),
                "food_category": merged_constraints.get("food_category"),
                "protein": merged_constraints.get("protein"),
                "max_delivery_minutes": merged_constraints.get("max_delivery_minutes"),
                "excluded_allergens": merged_constraints.get("excluded_allergens"),
            }
            search_args = {k: v for k, v in search_args.items() if v is not None}
            search_res = call_tool("search_restaurants", search_args)

            recs: list[dict[str, Any]] = []
            seen_exact: set[tuple[str, str, float]] = set()
            for r in search_res.get("restaurants", []):
                if not r.get("is_open"):
                    continue
                if constraints.get("same_restaurant") and sess.get("last_restaurant_id") and r["id"] != sess["last_restaurant_id"]:
                    continue
                for d in r.get("matching_dishes", []):
                    key = (r["id"], d["name"], float(d["price"]))
                    if key in seen_exact:
                        continue
                    seen_exact.add(key)
                    recs.append(
                        {
                            "dish_id": d["id"],
                            "dish_name": d["name"],
                            "restaurant_id": r["id"],
                            "restaurant_name": r["name"],
                            "cuisines": r.get("cuisines", []),
                            "price": d["price"],
                            "diet": d.get("canonical_diet") or d.get("diet", "veg"),
                            "jain_friendly": bool(d.get("jain_friendly", False)),
                            "spice_level": d.get("spice_level", 3),
                            "allergens": d.get("allergens", []),
                            "prep_minutes": d.get("prep_minutes", 15),
                            "eta_minutes": r.get("eta_minutes", 25),
                            "rating": d.get("rating", r.get("rating", 4.0)),
                            "available": True,
                        }
                    )

            sess["last_recommendations"] = recs
            recommended_dishes = recs[:12]
            from .commerce import CommerceService
            comparison_groups = CommerceService().build_comparison_groups(recommended_dishes)
            if recs:
                sess["last_dish"] = recs[0]
                sess["last_restaurant_id"] = recs[0]["restaurant_id"]
                items_str = ", ".join(
                    f"{r['dish_name']} [{r['diet']}] (₹{r['price']:.0f} @ {r['restaurant_name']})" for r in recs[:3]
                )
                budget_str = f" under ₹{merged_constraints['budget']}" if merged_constraints.get("budget") else ""
                header_diet = merged_constraints.get("diet") or (
                    "" if user_profile.get("diet") == "nonveg" else user_profile.get("diet", "veg")
                )
                reply = self.localizer.format(
                    resp_lang,
                    "found",
                    diet=header_diet,
                    budget_str=budget_str,
                    items=items_str,
                )
            else:
                requested_item = merged_constraints.get("food_item")
                if requested_item and resp_lang == "en":
                    reply = (
                        f"'{requested_item}' is currently unavailable in {user_profile.get('city', 'your city')} "
                        "under your dietary/budget constraints. Would you like me to suggest similar alternatives?"
                    )
                else:
                    reply = self.localizer.format(resp_lang, "no_results")

        cart_state = execute_mcp_tool("view_cart", {}, user_profile)
        sess["history"].append({"user": message, "assistant": reply, "lang": resp_lang})
        sess["history"] = sess["history"][-20:]
        self._save_session(sess)

        effective_constraints = {
            **constraints,
            "profile_diet": user_profile.get("diet"),
            "profile_allergens": user_profile.get("allergens", []),
            "profile_budget": user_profile.get("budget"),
        }

        return {
            "request_id": request_id,
            "session_id": sess["session_id"],
            "reply": reply,
            "detected_language": detected_lang,
            "response_language": resp_lang,
            "normalized_constraints": effective_constraints,
            "recommended_dishes": recommended_dishes,
            "comparison_groups": comparison_groups,
            "tool_calls": tool_calls,
            "cart": cart_state,
            "pending_confirmation": pending_confirmation,
            "requires_high_value_confirmation": requires_high_value,
            "safety_warnings": safety_warnings,
        }
