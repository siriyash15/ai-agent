import React from 'react';
import { X, Scale, Plus } from 'lucide-react';

export interface ComparisonOption {
  dish_id: string;
  dish_name: string;
  restaurant_id: string;
  restaurant_name: string;
  variant: string;
  price: number;
  portion_size: string;
  ingredients: string;
  included_sides: string;
  prep_minutes: number;
  rating: number;
  spice_level: number;
  allergens: string[];
  record_type: string;
}

export interface ComparisonGroup {
  restaurant_id: string;
  restaurant_name: string;
  base_dish_name: string;
  explanation: string;
  options: ComparisonOption[];
}

interface CompareModalProps {
  groups: ComparisonGroup[];
  busy: boolean;
  onClose: () => void;
  onSelectVariant: (opt: ComparisonOption) => void;
}

export const CompareModal: React.FC<CompareModalProps> = ({
  groups,
  busy,
  onClose,
  onSelectVariant,
}) => {
  if (!groups.length) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
      <div className="max-h-[85vh] w-full max-w-5xl overflow-y-auto rounded-3xl bg-white p-5 shadow-xl border border-orange-100 space-y-5">
        <div className="flex items-center justify-between border-b border-orange-100 pb-3">
          <div className="flex items-center gap-2">
            <Scale className="h-5 w-5 text-orange-500" />
            <h2 className="text-lg font-bold text-slate-900">Compare Menu Options</h2>
          </div>
          <button
            onClick={onClose}
            className="rounded-xl p-1.5 text-slate-500 hover:bg-slate-100"
            aria-label="Close comparison"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {groups.map((grp) => (
          <div key={`${grp.restaurant_id}-${grp.base_dish_name}`} className="space-y-3">
            <div className="rounded-2xl bg-orange-50 border border-orange-200 p-3.5 text-xs text-orange-950 leading-relaxed">
              <p className="font-bold text-orange-900 mb-1">
                {grp.base_dish_name} @ {grp.restaurant_name}
              </p>
              <p>{grp.explanation}</p>
            </div>

            <div className="overflow-x-auto rounded-2xl border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 font-semibold">
                  <tr>
                    <th className="p-3">Variant</th>
                    <th className="p-3">Price</th>
                    <th className="p-3">Portion Size</th>
                    <th className="p-3">Ingredients</th>
                    <th className="p-3">Included Sides</th>
                    <th className="p-3">Prep Time</th>
                    <th className="p-3">Rating</th>
                    <th className="p-3">Allergens</th>
                    <th className="p-3">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {grp.options.map((opt) => (
                    <tr key={opt.dish_id} className="hover:bg-orange-50/40">
                      <td className="p-3 font-medium text-slate-900">
                        <div>{opt.variant}</div>
                        <span
                          className={`mt-1 inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            opt.record_type.includes('Duplicate')
                              ? 'bg-slate-100 text-slate-600'
                              : 'bg-emerald-50 text-emerald-700'
                          }`}
                        >
                          {opt.record_type}
                        </span>
                      </td>
                      <td className="p-3 font-bold text-orange-600">₹{opt.price}</td>
                      <td className="p-3 text-slate-500">{opt.portion_size}</td>
                      <td className="p-3 text-slate-500">{opt.ingredients}</td>
                      <td className="p-3 text-slate-500">{opt.included_sides}</td>
                      <td className="p-3 text-slate-700">{opt.prep_minutes} mins</td>
                      <td className="p-3 text-slate-700">★ {Number(opt.rating).toFixed(1)}</td>
                      <td className="p-3 text-amber-800">
                        {opt.allergens.length > 0 ? opt.allergens.join(', ') : 'None listed'}
                      </td>
                      <td className="p-3">
                        <button
                          disabled={busy}
                          onClick={() => onSelectVariant(opt)}
                          className="inline-flex items-center gap-1 rounded-xl bg-orange-500 px-2.5 py-1.5 font-semibold text-white hover:bg-orange-600 disabled:opacity-50"
                        >
                          <Plus className="h-3.5 w-3.5" /> Add
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
