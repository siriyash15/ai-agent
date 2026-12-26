import React from 'react';
import { Clock, Flame, Plus, Minus, Star, ShieldAlert, Sparkles } from 'lucide-react';

export interface RecommendedDish {
  dish_id: string;
  dish_name: string;
  restaurant_id: string;
  restaurant_name: string;
  cuisines?: string[];
  price: number;
  diet: 'veg' | 'egg' | 'nonveg' | string;
  jain_friendly?: boolean;
  spice_level: number;
  allergens: string[];
  prep_minutes: number;
  eta_minutes: number;
  rating: number;
  available: boolean;
}

interface DishCardProps {
  dish: RecommendedDish;
  cartQty: number;
  busy: boolean;
  onAdd: (dish: RecommendedDish) => void;
  onDelta: (dish: RecommendedDish, delta: number) => void;
}

function getDishPhoto(name: string): string {
  const low = name.toLowerCase();
  if (low.includes('biryani')) {
    return 'https://images.unsplash.com/photo-1563379091339-03b21ab4a4f8?auto=format&fit=crop&w=600&q=80';
  }
  if (low.includes('dosa') || low.includes('idli') || low.includes('upma') || low.includes('uttapam')) {
    return 'https://images.unsplash.com/photo-1668236543090-82eba5ee5976?auto=format&fit=crop&w=600&q=80';
  }
  if (low.includes('paneer') || low.includes('tikka')) {
    return 'https://images.unsplash.com/photo-1631452180519-c014fe946bc7?auto=format&fit=crop&w=600&q=80';
  }
  if (low.includes('noodles') || low.includes('manchurian') || low.includes('fried rice')) {
    return 'https://images.unsplash.com/photo-1585032226651-759b368d7246?auto=format&fit=crop&w=600&q=80';
  }
  if (low.includes('thali') || low.includes('khichdi')) {
    return 'https://images.unsplash.com/photo-1546833999-b9f581a1996d?auto=format&fit=crop&w=600&q=80';
  }
  return 'https://images.unsplash.com/photo-1504674900247-0877df9cc836?auto=format&fit=crop&w=600&q=80';
}

const DIET_BADGE: Record<string, { label: string; dot: string; bg: string }> = {
  veg: { label: 'VEG', dot: 'bg-emerald-600', bg: 'bg-emerald-50 text-emerald-800 border-emerald-200' },
  egg: { label: 'EGG', dot: 'bg-amber-500', bg: 'bg-amber-50 text-amber-800 border-amber-200' },
  nonveg: { label: 'NON-VEG', dot: 'bg-rose-600', bg: 'bg-rose-50 text-rose-800 border-rose-200' },
};

export const DishCard: React.FC<DishCardProps> = ({ dish, cartQty, busy, onAdd, onDelta }) => {
  const badge = DIET_BADGE[dish.diet] || DIET_BADGE.veg;

  return (
    <div className="group flex flex-col overflow-hidden rounded-2xl border border-orange-100 bg-white shadow-sm transition hover:shadow-md">
      <div className="relative h-32 w-full overflow-hidden bg-orange-50">
        <img
          src={getDishPhoto(dish.dish_name)}
          alt={dish.dish_name}
          className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
          loading="lazy"
        />
        <div className="absolute top-2 left-2 flex flex-wrap gap-1.5">
          <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-bold ${badge.bg}`}>
            <span className={`h-1.5 w-1.5 rounded-full ${badge.dot}`} />
            {badge.label}
          </span>
          {dish.jain_friendly && (
            <span className="inline-flex items-center gap-1 rounded-full border border-teal-200 bg-teal-50 px-2 py-0.5 text-[10px] font-bold text-teal-800">
              <Sparkles className="h-2.5 w-2.5" /> JAIN
            </span>
          )}
        </div>
        <div className="absolute top-2 right-2 flex items-center gap-1 rounded-full bg-white/95 px-2 py-0.5 text-[11px] font-bold text-slate-800 shadow-sm">
          <Star className="h-3 w-3 fill-amber-400 text-amber-400" />
          {Number(dish.rating).toFixed(1)}
        </div>
      </div>

      <div className="flex flex-1 flex-col justify-between p-3.5 space-y-2.5">
        <div>
          <div className="flex items-start justify-between gap-2">
            <h3 className="font-bold text-slate-900 text-sm leading-snug">{dish.dish_name}</h3>
            <span className="shrink-0 font-bold text-orange-600 text-sm">₹{dish.price}</span>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">{dish.restaurant_name}</p>

          <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
            <span className="inline-flex items-center gap-1 rounded-md bg-orange-50 px-1.5 py-0.5 text-orange-800">
              <Clock className="h-3 w-3" /> {dish.eta_minutes}m ETA ({dish.prep_minutes}m prep)
            </span>
            <span className="inline-flex items-center gap-0.5 rounded-md bg-red-50 px-1.5 py-0.5 text-red-700" title={`Spice level ${dish.spice_level}/5`}>
              <Flame className="h-3 w-3" /> {dish.spice_level}/5
            </span>
          </div>

          {dish.allergens && dish.allergens.length > 0 && (
            <div className="mt-2 flex items-center gap-1 text-[11px] text-amber-800">
              <ShieldAlert className="h-3 w-3 shrink-0 text-amber-600" />
              <span>Contains: {dish.allergens.join(', ')}</span>
            </div>
          )}
        </div>

        <div className="pt-1 flex items-center justify-between border-t border-slate-100">
          <span className="text-[11px] font-medium text-emerald-700">
            {dish.available ? 'Available' : 'Unavailable'}
          </span>

          {cartQty === 0 ? (
            <button
              type="button"
              disabled={busy || !dish.available}
              onClick={() => onAdd(dish)}
              className="inline-flex items-center gap-1 rounded-xl bg-orange-500 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-orange-600 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" /> Add to Cart
            </button>
          ) : (
            <div className="inline-flex items-center gap-2 rounded-xl border border-orange-200 bg-orange-50 px-2 py-1">
              <button
                type="button"
                disabled={busy}
                onClick={() => onDelta(dish, -1)}
                className="rounded-lg p-1 text-orange-700 hover:bg-orange-100 disabled:opacity-50"
                aria-label="Decrease quantity"
              >
                <Minus className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-[1.25rem] text-center text-xs font-bold text-orange-900">{cartQty}</span>
              <button
                type="button"
                disabled={busy}
                onClick={() => onDelta(dish, 1)}
                className="rounded-lg p-1 text-orange-700 hover:bg-orange-100 disabled:opacity-50"
                aria-label="Increase quantity"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
