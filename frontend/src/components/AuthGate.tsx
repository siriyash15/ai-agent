import React, { useState } from 'react';
import { Lock, UserPlus, LogIn, Sparkles, AlertTriangle } from 'lucide-react';
import { apiUrl } from '../api';

interface AuthGateProps {
  onAuthenticated: (token: string, user: Record<string, unknown>) => void;
}

export const AuthGate: React.FC<AuthGateProps> = ({ onAuthenticated }) => {
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [city, setCity] = useState('Hyderabad');
  const [diet, setDiet] = useState<'veg' | 'jain' | 'eggetarian' | 'nonveg'>('veg');
  const [allergensText, setAllergensText] = useState('');
  const [budget, setBudget] = useState(500);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setBusy(true);
    try {
      const endpoint = mode === 'login' ? '/api/auth/login' : '/api/auth/signup';
      const body =
        mode === 'login'
          ? { email, password }
          : {
              name,
              email,
              password,
              city,
              diet,
              allergens: allergensText
                .split(',')
                .map((s) => s.trim())
                .filter(Boolean),
              budget,
            };
      const res = await fetch(apiUrl(endpoint), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.detail || 'Authentication failed.');
        return;
      }
      onAuthenticated(data.token, data.user);
    } catch {
      setError('Network error communicating with authentication service.');
    } finally {
      setBusy(false);
    }
  };

  const handleGuestDemo = async () => {
    setError('');
    setBusy(true);
    try {
      const res = await fetch(apiUrl('/api/eval/token'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ diet: 'veg', allergens: ['peanuts'], city: 'Hyderabad', budget: 500 }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError('Could not start guest session.');
        return;
      }
      const profRes = await fetch(apiUrl('/api/auth/profile'), {
        headers: { Authorization: `Bearer ${data.token}` },
      });
      const prof = profRes.ok ? await profRes.json() : { diet: 'veg', city: 'Hyderabad', budget: 500, allergens: ['peanuts'] };
      onAuthenticated(data.token, prof);
    } catch {
      setError('Network error starting guest session.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-orange-50 via-[#FFFBF5] to-amber-50 p-4">
      <div className="w-full max-w-md rounded-3xl bg-white p-6 shadow-lg border border-orange-100 space-y-5">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-orange-500 to-amber-500 text-white font-bold text-xl">
            G
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-900">Twiggy Genie 2.0</h1>
            <p className="text-xs text-slate-500">Sign in to access voice ordering, cart &amp; personalized safety</p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2 rounded-2xl bg-orange-50 p-1 text-xs font-semibold">
          <button
            type="button"
            onClick={() => {
              setMode('login');
              setError('');
            }}
            className={`flex items-center justify-center gap-1.5 rounded-xl py-2 ${
              mode === 'login' ? 'bg-white text-orange-700 shadow-xs' : 'text-slate-600'
            }`}
          >
            <LogIn className="h-3.5 w-3.5" /> Login
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('signup');
              setError('');
            }}
            className={`flex items-center justify-center gap-1.5 rounded-xl py-2 ${
              mode === 'signup' ? 'bg-white text-orange-700 shadow-xs' : 'text-slate-600'
            }`}
          >
            <UserPlus className="h-3.5 w-3.5" /> Sign Up
          </button>
        </div>

        {error && (
          <div className="flex items-center gap-2 rounded-xl bg-rose-50 border border-rose-200 p-3 text-xs text-rose-700">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-3 text-sm">
          {mode === 'signup' && (
            <div>
              <label className="block text-xs font-medium text-slate-600">Full Name</label>
              <input
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Aarav Sharma"
                className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 focus:border-orange-400 focus:outline-none"
              />
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-slate-600">Email</label>
            <input
              required
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 focus:border-orange-400 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600">Password</label>
            <input
              required
              type="password"
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 focus:border-orange-400 focus:outline-none"
            />
          </div>

          {mode === 'signup' && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-600">City</label>
                <input
                  required
                  value={city}
                  onChange={(e) => setCity(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-xs"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600">Diet</label>
                <select
                  value={diet}
                  onChange={(e) => setDiet(e.target.value as typeof diet)}
                  className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-xs"
                >
                  <option value="veg">Veg</option>
                  <option value="jain">Jain</option>
                  <option value="eggetarian">Eggetarian</option>
                  <option value="nonveg">Non-Veg</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600">Allergens</label>
                <input
                  value={allergensText}
                  onChange={(e) => setAllergensText(e.target.value)}
                  placeholder="peanuts, dairy"
                  className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-xs"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600">Budget (₹)</label>
                <input
                  type="number"
                  min={50}
                  value={budget}
                  onChange={(e) => setBudget(Number(e.target.value))}
                  className="mt-1 w-full rounded-xl border border-slate-200 px-3 py-2 text-xs"
                />
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={busy}
            className="w-full flex items-center justify-center gap-2 rounded-xl bg-orange-500 py-2.5 text-sm font-semibold text-white hover:bg-orange-600 disabled:opacity-50"
          >
            <Lock className="h-4 w-4" />
            {busy ? 'Please wait...' : mode === 'login' ? 'Login to Twiggy Genie' : 'Create Account'}
          </button>
        </form>

        <div className="border-t border-slate-100 pt-3">
          <button
            type="button"
            disabled={busy}
            onClick={handleGuestDemo}
            className="w-full flex items-center justify-center gap-1.5 rounded-xl border border-orange-200 bg-orange-50/60 py-2 text-xs font-semibold text-orange-800 hover:bg-orange-100"
          >
            <Sparkles className="h-3.5 w-3.5" /> Quick Eval Guest Session
          </button>
        </div>
      </div>
    </div>
  );
};
