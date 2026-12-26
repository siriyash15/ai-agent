"""Remote Streamable HTTP MCP Server exposing the 8 exact Twiggy Genie tools."""

from __future__ import annotations

import json
import secrets
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import JSONResponse

from .auth import get_current_user
from .commerce import CommerceService

mcp_router = APIRouter()
commerce = CommerceService()

MCP_PROTOCOL_VERSION = "2025-03-26"

# Exact 8 tools with typed input and output schemas
MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_restaurants",
        "description": "Search restaurants and safe matching dishes by city, cuisine, diet, price, rating, spice level, or delivery time.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "cuisine": {"type": "string"},
                "diet": {"type": "string", "enum": ["veg", "jain", "eggetarian", "nonveg"]},
                "max_price": {"type": "number"},
                "min_rating": {"type": "number"},
                "spice_level": {"type": "string", "enum": ["mild", "medium", "high"]},
                "query": {"type": "string"},
                "food_category": {"type": "string"},
                "protein": {"type": "string"},
                "max_delivery_minutes": {"type": "integer"},
                "excluded_allergens": {"type": "array", "items": {"type": "string"}},
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "restaurants": {"type": "array"},
                "count": {"type": "integer"},
            },
            "required": ["restaurants", "count"],
        },
    },
    {
        "name": "get_menu",
        "description": "Retrieve the full menu, prices, dietary tags, allergens, and open status for a restaurant.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "restaurant_id": {"type": "string"},
            },
            "required": ["restaurant_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "restaurant_id": {"type": "string"},
                "restaurant_name": {"type": "string"},
                "is_open": {"type": "boolean"},
                "eta_minutes": {"type": "integer"},
                "dishes": {"type": "array"},
            },
        },
    },
    {
        "name": "add_to_cart",
        "description": "Add or update a dish quantity in the authenticated user's cart after backend safety validation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dish_id": {"type": "string"},
                "quantity": {"type": "integer", "default": 1},
                "restaurant_id": {"type": "string"},
                "extra_excluded_allergens": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["dish_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array"},
                "subtotal": {"type": "number"},
                "total": {"type": "number"},
            },
        },
    },
    {
        "name": "view_cart",
        "description": "View the authenticated user's current cart contents and totals.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "items": {"type": "array"},
                "item_count": {"type": "integer"},
                "subtotal": {"type": "number"},
                "delivery_fee": {"type": "number"},
                "taxes": {"type": "number"},
                "total": {"type": "number"},
            },
            "required": ["items", "item_count", "total"],
        },
    },
    {
        "name": "preview_order",
        "description": "Preview the order and generate a time-limited, cart-bound confirmation_id required for place_order.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "confirmation_id": {"type": "string"},
                "expires_at": {"type": "string"},
                "eta_minutes": {"type": "integer"},
                "requires_high_value_confirmation": {"type": "boolean"},
                "summary": {"type": "object"},
            },
        },
    },
    {
        "name": "place_order",
        "description": "Place an order using a valid confirmation_id and explicit user approval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "confirmation_id": {"type": "string"},
                "user_approved": {"type": "boolean"},
                "high_value_confirmed": {"type": "boolean", "default": False},
            },
            "required": ["confirmation_id", "user_approved"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "status": {"type": "string"},
                "total": {"type": "number"},
                "eta_minutes": {"type": "integer"},
            },
        },
    },
    {
        "name": "track_order",
        "description": "Track the live status of an order belonging to the authenticated user.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "status": {"type": "string"},
                "eta_minutes": {"type": "integer"},
            },
        },
    },
    {
        "name": "cancel_order",
        "description": "Cancel an active order belonging to the authenticated user.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "status": {"type": "string"},
            },
        },
    },
]


def execute_mcp_tool(name: str, arguments: dict[str, Any], user_profile: dict[str, Any]) -> dict[str, Any]:
    """Dispatch an MCP tool call to the underlying CommerceService."""
    args = arguments or {}
    if name == "search_restaurants":
        return commerce.search_restaurants(
            user_profile=user_profile,
            city=args.get("city"),
            cuisine=args.get("cuisine"),
            diet=args.get("diet"),
            max_price=args.get("max_price"),
            min_rating=args.get("min_rating"),
            spice_level=args.get("spice_level"),
            query=args.get("query"),
            food_category=args.get("food_category"),
            protein=args.get("protein"),
            max_delivery_minutes=args.get("max_delivery_minutes"),
            excluded_allergens=args.get("excluded_allergens"),
        )
    if name == "get_menu":
        return commerce.get_menu(restaurant_id=args["restaurant_id"], user_profile=user_profile)
    if name == "add_to_cart":
        return commerce.add_to_cart(
            user_profile=user_profile,
            dish_id=args["dish_id"],
            quantity=int(args.get("quantity", 1)),
            restaurant_id=args.get("restaurant_id"),
            extra_excluded_allergens=args.get("extra_excluded_allergens"),
        )
    if name == "view_cart":
        return commerce.view_cart(user_id=user_profile["user_id"])
    if name == "preview_order":
        return commerce.preview_order(user_profile=user_profile)
    if name == "place_order":
        return commerce.place_order(
            user_profile=user_profile,
            confirmation_id=args.get("confirmation_id", ""),
            user_approved=bool(args.get("user_approved", False)),
            high_value_confirmed=bool(args.get("high_value_confirmed", False)),
        )
    if name == "track_order":
        return commerce.track_order(user_id=user_profile["user_id"], order_id=args["order_id"])
    if name == "cancel_order":
        return commerce.cancel_order(user_id=user_profile["user_id"], order_id=args["order_id"])
    return {"error": f"Unknown tool: {name}", "code": "UNKNOWN_TOOL"}


def _jsonrpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


@mcp_router.get("/mcp")
async def mcp_info(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "name": "twiggy-genie-mcp",
        "version": "1.0.0",
        "transport": "streamable-http",
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "user_id": user["user_id"],
        "tools_count": len(MCP_TOOLS),
    }


@mcp_router.delete("/mcp")
async def mcp_close(user: dict[str, Any] = Depends(get_current_user)) -> Response:
    return Response(status_code=204)


@mcp_router.post("/mcp")
async def mcp_endpoint(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
    mcp_session_id: Optional[str] = Header(default=None, alias="Mcp-Session-Id"),
) -> Response:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(_jsonrpc_err(None, -32700, "Parse error"), status_code=400)

    session_id = mcp_session_id or f"mcp_{secrets.token_hex(8)}"
    headers = {"Mcp-Session-Id": session_id}

    method = payload.get("method")
    req_id = payload.get("id")
    params = payload.get("params") or {}

    # Notifications have no id
    if method and method.startswith("notifications/"):
        return Response(status_code=202, headers=headers)

    if method == "initialize":
        result = {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "twiggy-genie-mcp", "version": "1.0.0"},
        }
        return JSONResponse(_jsonrpc_ok(req_id, result), headers=headers)

    if method == "ping":
        return JSONResponse(_jsonrpc_ok(req_id, {}), headers=headers)

    if method == "tools/list":
        return JSONResponse(_jsonrpc_ok(req_id, {"tools": MCP_TOOLS}), headers=headers)

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if not tool_name:
            return JSONResponse(_jsonrpc_err(req_id, -32602, "Missing tool name"), status_code=400, headers=headers)
        try:
            tool_result = execute_mcp_tool(tool_name, arguments, user)
            is_error = "error" in tool_result
            result = {
                "content": [{"type": "text", "text": json.dumps(tool_result, ensure_ascii=False)}],
                "structuredContent": tool_result,
                "isError": is_error,
            }
            return JSONResponse(_jsonrpc_ok(req_id, result), headers=headers)
        except KeyError as exc:
            return JSONResponse(
                _jsonrpc_err(req_id, -32602, f"Missing required argument: {exc}"),
                status_code=400,
                headers=headers,
            )

    return JSONResponse(_jsonrpc_err(req_id, -32601, f"Method not found: {method}"), status_code=404, headers=headers)
