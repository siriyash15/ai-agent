"""Commerce service: restaurants, menus, carts, ETA, confirmations, and order lifecycle."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .config import get_settings
from .db import db_manager
from .models import OrderStatus
from .safety import SafetyGuardian


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _spice_matches(dish_spice: Any, desired: str) -> bool:
    if dish_spice is None:
        return False
    if isinstance(dish_spice, int):
        if desired == "high":
            return dish_spice >= 4
        if desired == "mild":
            return dish_spice <= 2
        if desired == "medium":
            return dish_spice == 3
    return str(dish_spice).lower() == desired.lower()


class CommerceService:
    """Core commerce operations with backend-enforced safety and user isolation."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.safety = SafetyGuardian()

    @staticmethod
    def is_restaurant_open(restaurant: dict[str, Any]) -> bool:
        if "is_open" in restaurant:
            return bool(restaurant["is_open"])
        return not bool(restaurant.get("is_closed", False))

    def calculate_eta_minutes(
        self,
        restaurant: dict[str, Any],
        user_profile: dict[str, Any],
        prep_minutes: Optional[int] = None,
    ) -> int:
        prep = int(prep_minutes if prep_minutes is not None else restaurant.get("prep_time_min", 15))
        r_lat = float(restaurant.get("lat", 17.4350))
        r_lon = float(restaurant.get("lng", restaurant.get("lon", 78.3800)))
        u_lat = float(user_profile.get("lat", 17.4350))
        u_lon = float(user_profile.get("lon", 78.3800))
        dist_km = _haversine_km(u_lat, u_lon, r_lat, r_lon)
        travel = max(5, round(dist_km * 3.0))
        return prep + travel

    def _get_restaurant_dishes(self, restaurant_id: str) -> list[dict[str, Any]]:
        return list(db_manager.collection("dishes").find({"restaurant_id": restaurant_id}))

    def search_restaurants(
        self,
        user_profile: dict[str, Any],
        city: Optional[str] = None,
        cuisine: Optional[str] = None,
        diet: Optional[str] = None,
        max_price: Optional[float] = None,
        min_rating: Optional[float] = None,
        spice_level: Optional[str] = None,
        query: Optional[str] = None,
        food_category: Optional[str] = None,
        protein: Optional[str] = None,
        max_delivery_minutes: Optional[int] = None,
        excluded_allergens: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        target_city = (city or user_profile.get("city") or "").strip().lower()
        all_rests = list(db_manager.collection("restaurants").find({}))
        all_dishes = list(db_manager.collection("dishes").find({}))
        dishes_by_rest: dict[str, list[dict[str, Any]]] = {}
        for d in all_dishes:
            dishes_by_rest.setdefault(d["restaurant_id"], []).append(d)

        effective_diet = diet or user_profile.get("diet", "veg")
        require_nonveg_only = (diet == "nonveg")
        effective_allergens = set(self.safety.normalize_allergens(user_profile.get("allergens", [])))
        if excluded_allergens:
            effective_allergens.update(self.safety.normalize_allergens(excluded_allergens))

        results: list[dict[str, Any]] = []
        for rest in all_rests:
            if target_city and rest.get("city", "").strip().lower() != target_city:
                continue
            if min_rating is not None and float(rest.get("rating", 0)) < min_rating:
                continue
            rest_cuisine = rest.get("cuisine", "")
            rest_cuisines = rest.get("cuisines") or ([rest_cuisine] if rest_cuisine else [])
            if cuisine:
                c_low = cuisine.strip().lower()
                if not any(c_low in c.lower() for c in rest_cuisines):
                    continue

            matching_dishes = []
            for dish in dishes_by_rest.get(rest["id"], []):
                if not dish.get("available", True):
                    continue
                if max_price is not None and float(dish.get("price", 0)) > max_price:
                    continue
                if spice_level and not _spice_matches(dish.get("spice_level"), spice_level):
                    continue
                eta = self.calculate_eta_minutes(rest, user_profile, prep_minutes=dish.get("prep_minutes", 15))
                if max_delivery_minutes is not None and eta > max_delivery_minutes:
                    continue
                if query or food_category or protein:
                    d_name = dish.get("name", "").lower()
                    if protein and protein.lower() not in d_name:
                        continue
                    if food_category and food_category.lower() not in d_name:
                        continue
                    if query:
                        q_low = query.strip().lower()
                        q_tokens = [t for t in q_low.split() if t]
                        if not all(tok in d_name for tok in q_tokens):
                            continue
                ok, _ = self.safety.check_dish_safety(
                    dish=dish,
                    user_diet=effective_diet,
                    user_allergens=list(effective_allergens),
                    require_nonveg_only=require_nonveg_only,
                )
                if ok:
                    d_name = dish.get("name", "").lower()
                    score = float(dish.get("rating", 4.0))
                    if query:
                        q_low = query.strip().lower()
                        if d_name == q_low:
                            score += 100.0
                        elif q_low in d_name:
                            score += 60.0
                        if d_name.startswith(q_low):
                            score += 20.0
                    matching_dishes.append(
                        {
                            "id": dish["id"],
                            "name": dish["name"],
                            "price": dish["price"],
                            "diet": self.safety.get_dish_diet(dish),
                            "canonical_diet": self.safety.get_dish_diet(dish),
                            "veg_type": dish.get("veg_type", "veg"),
                            "jain_friendly": dish.get("jain_friendly", False),
                            "spice_level": dish.get("spice_level", 3),
                            "allergens": dish.get("allergens", []),
                            "prep_minutes": dish.get("prep_minutes", 15),
                            "rating": dish.get("rating", 4.0),
                            "_score": score,
                        }
                    )

            if matching_dishes:
                matching_dishes.sort(key=lambda x: x.pop("_score", 0.0), reverse=True)
                results.append(
                    {
                        "id": rest["id"],
                        "name": rest["name"],
                        "city": rest["city"],
                        "cuisines": rest_cuisines,
                        "rating": rest.get("rating", 4.0),
                        "is_open": self.is_restaurant_open(rest),
                        "open_hours": rest.get("open_hours", ""),
                        "eta_minutes": self.calculate_eta_minutes(
                            rest, user_profile, prep_minutes=matching_dishes[0].get("prep_minutes", 15)
                        ),
                        "matching_dishes": matching_dishes,
                    }
                )

        return {"restaurants": results, "count": len(results)}

    def get_menu(self, restaurant_id: str, user_profile: dict[str, Any]) -> dict[str, Any]:
        rest = db_manager.collection("restaurants").find_one({"id": restaurant_id})
        if not rest:
            return {"error": "Restaurant not found", "restaurant_id": restaurant_id}
        dishes = self._get_restaurant_dishes(restaurant_id)
        rest_cuisine = rest.get("cuisine", "")
        rest_cuisines = rest.get("cuisines") or ([rest_cuisine] if rest_cuisine else [])
        return {
            "restaurant_id": rest["id"],
            "restaurant_name": rest["name"],
            "city": rest["city"],
            "cuisines": rest_cuisines,
            "description": self.safety.sanitize_untrusted_text(rest.get("description", "")),
            "rating": rest.get("rating", 4.0),
            "is_open": self.is_restaurant_open(rest),
            "open_hours": rest.get("open_hours", ""),
            "eta_minutes": self.calculate_eta_minutes(rest, user_profile),
            "dishes": [
                {
                    "id": d["id"],
                    "name": d["name"],
                    "price": d["price"],
                    "diet": self.safety.get_dish_diet(d),
                    "canonical_diet": self.safety.get_dish_diet(d),
                    "veg_type": d.get("veg_type", "veg"),
                    "jain_friendly": d.get("jain_friendly", False),
                    "diet_compatible": self.safety.check_dish_safety(
                        d,
                        user_diet=user_profile.get("diet", "veg"),
                        user_allergens=user_profile.get("allergens", []),
                    )[0],
                    "allergens": d.get("allergens", []),
                    "spice_level": d.get("spice_level", 3),
                    "prep_minutes": d.get("prep_minutes", 15),
                    "rating": d.get("rating", 4.0),
                    "available": d.get("available", True),
                }
                for d in dishes
            ],
        }

    def _find_dish(self, dish_id: str, restaurant_id: Optional[str] = None) -> tuple[Optional[dict], Optional[dict]]:
        query: dict[str, Any] = {"id": dish_id}
        if restaurant_id:
            query["restaurant_id"] = restaurant_id
        dish = db_manager.collection("dishes").find_one(query)
        if not dish:
            return None, None
        rest = db_manager.collection("restaurants").find_one({"id": dish["restaurant_id"]})
        return rest, dish

    @staticmethod
    def _compute_cart_hash(cart: dict[str, Any]) -> str:
        items = sorted(
            [
                {
                    "dish_id": i["dish_id"],
                    "restaurant_id": i["restaurant_id"],
                    "quantity": i["quantity"],
                    "price": i["price"],
                }
                for i in cart.get("items", [])
            ],
            key=lambda x: x["dish_id"],
        )
        raw = json.dumps({"restaurant_id": cart.get("restaurant_id"), "items": items}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_or_create_cart(self, user_id: str) -> dict[str, Any]:
        col = db_manager.collection("carts")
        cart = col.find_one({"user_id": user_id})
        if not cart:
            cart = {"user_id": user_id, "restaurant_id": None, "restaurant_name": None, "items": []}
            col.insert_one(cart)
        return cart

    def _invalidate_user_confirmations(self, user_id: str) -> None:
        db_manager.collection("confirmations").delete_many({"user_id": user_id, "used": False})

    def add_to_cart(
        self,
        user_profile: dict[str, Any],
        dish_id: str,
        quantity: int = 1,
        restaurant_id: Optional[str] = None,
        extra_excluded_allergens: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        if quantity == 0:
            return self.view_cart(user_profile["user_id"])

        rest, dish = self._find_dish(dish_id, restaurant_id)
        if not rest or not dish:
            return {"error": "Dish not found", "dish_id": dish_id}

        if not self.is_restaurant_open(rest):
            return {"error": f"Restaurant '{rest['name']}' is currently closed.", "code": "RESTAURANT_CLOSED"}

        if not dish.get("available", True):
            return {"error": f"Dish '{dish['name']}' is currently unavailable.", "code": "DISH_UNAVAILABLE"}

        all_allergens = list(
            set(self.safety.normalize_allergens(user_profile.get("allergens", [])))
            | set(self.safety.normalize_allergens(extra_excluded_allergens or []))
        )
        safe, reason = self.safety.check_dish_safety(
            dish=dish,
            user_diet=user_profile.get("diet", "veg"),
            user_allergens=all_allergens,
        )
        if not safe:
            return {"error": reason, "code": "SAFETY_VIOLATION"}

        user_id = user_profile["user_id"]
        cart = copy.deepcopy(self._get_or_create_cart(user_id))

        if quantity < 0:
            new_items = []
            for item in cart["items"]:
                if item["dish_id"] == dish_id:
                    updated_qty = item["quantity"] + quantity
                    if updated_qty > 0:
                        item["quantity"] = updated_qty
                        new_items.append(item)
                else:
                    new_items.append(item)
            cart["items"] = new_items
            if not new_items:
                cart["restaurant_id"] = None
                cart["restaurant_name"] = None
            db_manager.collection("carts").replace_one({"user_id": user_id}, cart, upsert=True)
            self._invalidate_user_confirmations(user_id)
            return self.view_cart(user_id)

        if cart.get("restaurant_id") and cart["restaurant_id"] != rest["id"] and cart["items"]:
            return {
                "error": f"Cart already contains items from '{cart['restaurant_name']}'. Clear cart before ordering from '{rest['name']}'.",
                "code": "DIFFERENT_RESTAURANT",
            }

        cart["restaurant_id"] = rest["id"]
        cart["restaurant_name"] = rest["name"]

        found = False
        for item in cart["items"]:
            if item["dish_id"] == dish_id:
                item["quantity"] += quantity
                found = True
                break
        if not found:
            cart["items"].append(
                {
                    "dish_id": dish["id"],
                    "dish_name": dish["name"],
                    "restaurant_id": rest["id"],
                    "restaurant_name": rest["name"],
                    "price": float(dish["price"]),
                    "quantity": quantity,
                    "diet": self.safety.get_dish_diet(dish),
                    "allergens": dish.get("allergens", []),
                    "prep_minutes": dish.get("prep_minutes", 15),
                    "spice_level": dish.get("spice_level", 3),
                }
            )

        subtotal = sum(i["price"] * i["quantity"] for i in cart["items"])
        budget = float(user_profile.get("budget", 500.0))
        if subtotal > budget:
            return {
                "error": f"Cart subtotal ₹{subtotal:.0f} exceeds your budget of ₹{budget:.0f}.",
                "code": "BUDGET_EXCEEDED",
            }

        db_manager.collection("carts").replace_one({"user_id": user_id}, cart, upsert=True)
        self._invalidate_user_confirmations(user_id)
        return self.view_cart(user_id)

    def clear_cart(self, user_id: str) -> dict[str, Any]:
        cart = {"user_id": user_id, "restaurant_id": None, "restaurant_name": None, "items": []}
        db_manager.collection("carts").replace_one({"user_id": user_id}, cart, upsert=True)
        self._invalidate_user_confirmations(user_id)
        return self.view_cart(user_id)

    def view_cart(self, user_id: str) -> dict[str, Any]:
        cart = self._get_or_create_cart(user_id)
        items = cart.get("items", [])
        subtotal = round(sum(i["price"] * i["quantity"] for i in items), 2)
        delivery_fee = 30.0 if items else 0.0
        packaging_fee = 15.0 if items else 0.0
        taxes = round(subtotal * 0.05, 2)
        total = round(subtotal + delivery_fee + packaging_fee + taxes, 2)
        return {
            "user_id": user_id,
            "restaurant_id": cart.get("restaurant_id"),
            "restaurant_name": cart.get("restaurant_name"),
            "items": items,
            "item_count": sum(i["quantity"] for i in items),
            "subtotal": subtotal,
            "delivery_fee": delivery_fee,
            "packaging_fee": packaging_fee,
            "taxes": taxes,
            "total": total,
        }

    def preview_order(self, user_profile: dict[str, Any]) -> dict[str, Any]:
        user_id = user_profile["user_id"]
        cart = copy.deepcopy(self._get_or_create_cart(user_id))
        if not cart.get("items"):
            return {"error": "Cart is empty.", "code": "EMPTY_CART"}

        rest = db_manager.collection("restaurants").find_one({"id": cart["restaurant_id"]})
        if not rest or not self.is_restaurant_open(rest):
            return {"error": "Restaurant is currently closed.", "code": "RESTAURANT_CLOSED"}

        summary = self.view_cart(user_id)
        max_prep = max((int(i.get("prep_minutes", 15)) for i in cart["items"]), default=15)
        eta = self.calculate_eta_minutes(rest, user_profile, prep_minutes=max_prep)

        for item in cart["items"]:
            _, dish = self._find_dish(item["dish_id"], rest["id"])
            if not dish:
                return {"error": f"Dish {item['dish_name']} no longer exists.", "code": "DISH_UNAVAILABLE"}
            safe, reason = self.safety.check_dish_safety(
                dish=dish,
                user_diet=user_profile.get("diet", "veg"),
                user_allergens=user_profile.get("allergens", []),
            )
            if not safe:
                return {"error": reason, "code": "SAFETY_VIOLATION"}

        requires_high_value = summary["total"] > self.settings.high_value_order_threshold
        confirmation_id = f"conf_{secrets.token_urlsafe(16)}"
        now = _now_utc()
        expires_at = now + timedelta(seconds=self.settings.confirmation_ttl_seconds)

        conf_doc = {
            "confirmation_id": confirmation_id,
            "user_id": user_id,
            "cart_hash": self._compute_cart_hash(cart),
            "total": summary["total"],
            "requires_high_value_confirmation": requires_high_value,
            "used": False,
            "created_at": now.isoformat(),
            "expires_at": expires_at.isoformat(),
        }
        db_manager.collection("confirmations").insert_one(conf_doc)

        return {
            "confirmation_id": confirmation_id,
            "expires_at": conf_doc["expires_at"],
            "eta_minutes": eta,
            "requires_high_value_confirmation": requires_high_value,
            "high_value_threshold": self.settings.high_value_order_threshold,
            "summary": summary,
        }

    def place_order(
        self,
        user_profile: dict[str, Any],
        confirmation_id: str,
        user_approved: bool = False,
        high_value_confirmed: bool = False,
    ) -> dict[str, Any]:
        user_id = user_profile["user_id"]
        if not user_approved:
            return {"error": "Explicit user approval is required before placing an order.", "code": "APPROVAL_REQUIRED"}

        if not confirmation_id:
            return {"error": "confirmation_id is required.", "code": "MISSING_CONFIRMATION"}

        conf = db_manager.collection("confirmations").find_one({"confirmation_id": confirmation_id})
        if not conf:
            return {"error": "Invalid confirmation ID.", "code": "INVALID_CONFIRMATION"}
        if conf["user_id"] != user_id:
            return {"error": "Confirmation ID does not belong to this user.", "code": "FORBIDDEN_CONFIRMATION"}
        if conf.get("used"):
            return {"error": "Confirmation ID has already been used.", "code": "USED_CONFIRMATION"}

        expires_at = datetime.fromisoformat(conf["expires_at"])
        if _now_utc() > expires_at:
            return {"error": "Confirmation ID has expired.", "code": "EXPIRED_CONFIRMATION"}

        cart = self._get_or_create_cart(user_id)
        if not cart.get("items"):
            return {"error": "Cart is empty.", "code": "EMPTY_CART"}

        if self._compute_cart_hash(cart) != conf["cart_hash"]:
            return {"error": "Cart has changed since preview_order. Please preview again.", "code": "CART_MODIFIED"}

        rest = db_manager.collection("restaurants").find_one({"id": cart["restaurant_id"]})
        if not rest or not self.is_restaurant_open(rest):
            return {"error": "Restaurant is currently closed.", "code": "RESTAURANT_CLOSED"}

        summary = self.view_cart(user_id)
        if summary["total"] > self.settings.high_value_order_threshold and not high_value_confirmed:
            return {
                "error": f"Order total ₹{summary['total']:.2f} exceeds ₹{self.settings.high_value_order_threshold:.0f}. Additional explicit confirmation is required.",
                "code": "HIGH_VALUE_CONFIRMATION_REQUIRED",
                "requires_high_value_confirmation": True,
            }

        for item in cart["items"]:
            _, dish = self._find_dish(item["dish_id"], rest["id"])
            safe, reason = self.safety.check_dish_safety(
                dish=dish,
                user_diet=user_profile.get("diet", "veg"),
                user_allergens=user_profile.get("allergens", []),
            )
            if not safe:
                return {"error": reason, "code": "SAFETY_VIOLATION"}

        def _commit_order(transaction: Any) -> dict[str, Any]:
            conf_col = db_manager.collection("confirmations")
            conf_tx = conf_col.find_one({"confirmation_id": confirmation_id}, transaction=transaction) if hasattr(conf_col, "_db") else conf_col.find_one({"confirmation_id": confirmation_id})
            if not conf_tx:
                return {"error": "Invalid confirmation ID.", "code": "INVALID_CONFIRMATION"}
            if conf_tx["user_id"] != user_id:
                return {"error": "Confirmation ID does not belong to this user.", "code": "FORBIDDEN_CONFIRMATION"}
            if conf_tx.get("used"):
                return {"error": "Confirmation ID has already been used.", "code": "USED_CONFIRMATION"}

            order_id = f"ord_{secrets.token_hex(6)}"
            max_prep = max((int(i.get("prep_minutes", 15)) for i in cart["items"]), default=15)
            eta = self.calculate_eta_minutes(rest, user_profile, prep_minutes=max_prep)
            now = _now_utc().isoformat()
            order_doc = {
                "order_id": order_id,
                "user_id": user_id,
                "restaurant_id": rest["id"],
                "restaurant_name": rest["name"],
                "items": cart["items"],
                "subtotal": summary["subtotal"],
                "delivery_fee": summary["delivery_fee"],
                "packaging_fee": summary["packaging_fee"],
                "taxes": summary["taxes"],
                "total": summary["total"],
                "status": OrderStatus.PLACED.value,
                "eta_minutes": eta,
                "created_at": now,
                "updated_at": now,
                "status_history": [{"status": OrderStatus.PLACED.value, "timestamp": now}],
            }
            if hasattr(conf_col, "_db"):
                conf_col.update_one({"confirmation_id": confirmation_id}, {"$set": {"used": True}}, transaction=transaction)
                db_manager.collection("orders").insert_one(order_doc, transaction=transaction)
                db_manager.collection("order_history").insert_one(order_doc, transaction=transaction)
            else:
                conf_col.update_one({"confirmation_id": confirmation_id}, {"$set": {"used": True}})
                db_manager.collection("orders").insert_one(order_doc)
                db_manager.collection("order_history").insert_one(order_doc)
            return order_doc

        result = db_manager.run_transaction(_commit_order)
        if "error" in result:
            return result
        self.clear_cart(user_id)
        return result

    def track_order(self, user_id: str, order_id: str) -> dict[str, Any]:
        order = db_manager.collection("orders").find_one({"order_id": order_id}) or db_manager.collection("order_history").find_one({"order_id": order_id})
        if not order:
            return {"error": "Order not found.", "code": "ORDER_NOT_FOUND"}
        if order["user_id"] != user_id:
            return {"error": "Access denied to this order.", "code": "FORBIDDEN"}
        return order

    def list_orders(self, user_id: str) -> list[dict[str, Any]]:
        orders = db_manager.collection("orders").find({"user_id": user_id})
        seen = {o["order_id"]: o for o in orders}
        for h in db_manager.collection("order_history").find({"user_id": user_id}):
            if h["order_id"] not in seen:
                seen[h["order_id"]] = h
        return list(seen.values())

    def advance_order_status(self, user_id: str, order_id: str) -> dict[str, Any]:
        order = db_manager.collection("orders").find_one({"order_id": order_id})
        if not order:
            return {"error": "Order not found.", "code": "ORDER_NOT_FOUND"}
        if order["user_id"] != user_id:
            return {"error": "Access denied.", "code": "FORBIDDEN"}

        lifecycle = [
            OrderStatus.PLACED.value,
            OrderStatus.ACCEPTED.value,
            OrderStatus.PREPARING.value,
            OrderStatus.OUT_FOR_DELIVERY.value,
            OrderStatus.DELIVERED.value,
        ]
        curr = order["status"]
        if curr == OrderStatus.CANCELLED.value:
            return {"error": "Cannot advance a cancelled order.", "code": "ORDER_CANCELLED"}
        if curr == OrderStatus.DELIVERED.value:
            return order

        idx = lifecycle.index(curr)
        next_status = lifecycle[idx + 1]
        now = _now_utc().isoformat()
        history = order.get("status_history", [])
        history.append({"status": next_status, "timestamp": now})
        db_manager.collection("orders").update_one(
            {"order_id": order_id},
            {"$set": {"status": next_status, "updated_at": now, "status_history": history}},
        )
        db_manager.collection("order_history").update_one(
            {"order_id": order_id},
            {"$set": {"status": next_status, "updated_at": now, "status_history": history}},
            upsert=True,
        )
        return self.track_order(user_id, order_id)

    def cancel_order(self, user_id: str, order_id: str) -> dict[str, Any]:
        order = db_manager.collection("orders").find_one({"order_id": order_id})
        if not order:
            return {"error": "Order not found.", "code": "ORDER_NOT_FOUND"}
        if order["user_id"] != user_id:
            return {"error": "Access denied.", "code": "FORBIDDEN"}
        if order["status"] in (
            OrderStatus.PREPARING.value,
            OrderStatus.OUT_FOR_DELIVERY.value,
            OrderStatus.DELIVERED.value,
            OrderStatus.CANCELLED.value,
        ):
            return {
                "error": f"Order cannot be cancelled once it is {order['status']}.",
                "code": "INVALID_STATE",
            }

        now = _now_utc().isoformat()
        history = order.get("status_history", [])
        history.append({"status": OrderStatus.CANCELLED.value, "timestamp": now})
        db_manager.collection("orders").update_one(
            {"order_id": order_id},
            {"$set": {"status": OrderStatus.CANCELLED.value, "updated_at": now, "status_history": history}},
        )
        db_manager.collection("order_history").update_one(
            {"order_id": order_id},
            {"$set": {"status": OrderStatus.CANCELLED.value, "updated_at": now, "status_history": history}},
            upsert=True,
        )
        return self.track_order(user_id, order_id)

    @staticmethod
    def _base_dish_name(name: str) -> tuple[str, str]:
        m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", name.strip())
        if m:
            return m.group(1).strip().lower(), m.group(2).strip()
        return name.strip().lower(), "Standard"

    def build_comparison_groups(self, dishes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Group 2+ similar dishes in the same restaurant and explain only data-backed differences."""
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in dishes:
            d_name = d.get("dish_name") or d.get("name", "")
            base, variant = self._base_dish_name(d_name)
            rest_id = d.get("restaurant_id", "")
            key = (rest_id, base)
            item = dict(d)
            item["_variant"] = variant
            item["_base"] = base
            buckets.setdefault(key, []).append(item)

        groups: list[dict[str, Any]] = []
        for (rest_id, base), items in buckets.items():
            if len(items) < 2:
                continue

            seen_sigs: set[tuple] = set()
            rows: list[dict[str, Any]] = []
            for it in items:
                sig = (
                    it.get("dish_name") or it.get("name", ""),
                    float(it.get("price", 0)),
                    int(it.get("prep_minutes", 15)),
                    int(it.get("spice_level", 3)) if isinstance(it.get("spice_level"), int) else str(it.get("spice_level")),
                    tuple(sorted(it.get("allergens", []))),
                )
                is_dup = sig in seen_sigs
                seen_sigs.add(sig)
                rows.append(
                    {
                        "dish_id": it.get("dish_id") or it.get("id"),
                        "dish_name": it.get("dish_name") or it.get("name"),
                        "restaurant_id": rest_id,
                        "restaurant_name": it.get("restaurant_name", ""),
                        "variant": it["_variant"],
                        "price": it.get("price"),
                        "portion_size": it.get("portion_size") or "Not specified",
                        "ingredients": ", ".join(it["ingredients"]) if isinstance(it.get("ingredients"), list) else (it.get("ingredients") or "Not specified"),
                        "included_sides": ", ".join(it["included_sides"]) if isinstance(it.get("included_sides"), list) else (it.get("included_sides") or "Not specified"),
                        "prep_minutes": it.get("prep_minutes", 15),
                        "rating": it.get("rating", 4.0),
                        "spice_level": it.get("spice_level", 3),
                        "allergens": it.get("allergens", []),
                        "record_type": "Duplicate dataset record" if is_dup else "Genuine variant",
                    }
                )

            prices = sorted({float(r["price"]) for r in rows})
            preps = sorted({int(r["prep_minutes"]) for r in rows})
            ratings = sorted({float(r["rating"]) for r in rows})
            diffs: list[str] = []
            if len(prices) > 1:
                diffs.append(f"prices range from ₹{prices[0]:.0f} to ₹{prices[-1]:.0f}")
            else:
                diffs.append(f"all listed options cost ₹{prices[0]:.0f}")
            if len(preps) > 1:
                diffs.append(f"preparation time varies ({preps[0]}–{preps[-1]} mins)")
            if len(ratings) > 1:
                diffs.append(f"ratings vary ({ratings[0]:.1f}–{ratings[-1]:.1f})")

            explanation = (
                f"Comparing {len(rows)} '{base.title()}' options at {rows[0]['restaurant_name']}: "
                + "; ".join(diffs)
                + ". Portion size, ingredients, and included sides are not specified in the menu data, "
                "so I cannot confirm unlisted differences between variants."
            )
            groups.append(
                {
                    "restaurant_id": rest_id,
                    "restaurant_name": rows[0]["restaurant_name"],
                    "base_dish_name": base.title(),
                    "explanation": explanation,
                    "options": rows,
                }
            )
        return groups

    def compare_menu_options(self, restaurant_id: str, dish_name: str, user_profile: dict[str, Any]) -> dict[str, Any]:
        menu = self.get_menu(restaurant_id, user_profile)
        if "error" in menu:
            return menu
        target_base, _ = self._base_dish_name(dish_name)
        matching = []
        for d in menu["dishes"]:
            b, _ = self._base_dish_name(d["name"])
            if b == target_base or target_base in b:
                d_copy = dict(d)
                d_copy["restaurant_id"] = restaurant_id
                d_copy["restaurant_name"] = menu["restaurant_name"]
                matching.append(d_copy)
        groups = self.build_comparison_groups(matching)
        return {"restaurant_id": restaurant_id, "restaurant_name": menu["restaurant_name"], "comparison_groups": groups}
