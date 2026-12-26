import React, { useEffect, useMemo, useRef, useState } from 'react';
import { apiUrl } from './api';
import {
  Mic,
  MicOff,
  Send,
  ShoppingCart,
  Volume2,
  VolumeX,
  ShieldCheck,
  Globe,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  Trash2,
  Plus,
  Minus,
  ChevronDown,
  ChevronUp,
  Terminal,
  SlidersHorizontal,
  Square,
  Scale,
  LogOut,
  Save,
} from 'lucide-react';
import { encodeWav16kMono, pickSupportedMimeType } from './audioUtils';
import { DishCard, RecommendedDish } from './components/DishCard';
import { CompareModal, ComparisonGroup } from './components/CompareModal';
import { AuthGate } from './components/AuthGate';

type VoiceState =
  | 'Idle'
  | 'Requesting microphone permission'
  | 'Listening'
  | 'Processing speech'
  | 'Understanding request'
  | 'Executing tool'
  | 'Speaking response'
  | 'Error';

interface ToolTrace {
  tool: string;
  arguments: Record<string, unknown>;
  result: Record<string, unknown>;
}

interface ChatMessage {
  role: 'user' | 'assistant';
  text: string;
  lang?: string;
  dishes?: RecommendedDish[];
  comparisonGroups?: ComparisonGroup[];
  constraints?: Record<string, unknown>;
  toolCalls?: ToolTrace[];
}

interface CartItem {
  dish_id: string;
  dish_name: string;
  restaurant_id: string;
  restaurant_name: string;
  price: number;
  quantity: number;
  diet: string;
}

interface CartState {
  restaurant_id?: string | null;
  restaurant_name?: string | null;
  items: CartItem[];
  item_count?: number;
  subtotal: number;
  delivery_fee: number;
  packaging_fee: number;
  taxes: number;
  total: number;
}

interface OrderState {
  order_id: string;
  status: string;
  total: number;
  eta_minutes: number;
  restaurant_name: string;
}

const LANGUAGE_OPTIONS = [
  { code: 'auto', label: 'Auto Detect' },
  { code: 'en', label: 'English' },
  { code: 'te', label: 'తెలుగు (Telugu)' },
  { code: 'hi', label: 'हिन्दी (Hindi)' },
  { code: 'ta', label: 'தமிழ் (Tamil)' },
  { code: 'kn', label: 'ಕನ್ನಡ (Kannada)' },
  { code: 'ml', label: 'മലയാളം (Malayalam)' },
  { code: 'bn', label: 'বাংলা (Bengali)' },
  { code: 'mr', label: 'मराठी (Marathi)' },
  { code: 'gu', label: 'ગુજરાતી (Gujarati)' },
  { code: 'pa', label: 'ਪੰਜਾਬੀ (Punjabi)' },
  { code: 'or', label: 'ଓଡ଼ିଆ (Odia)' },
  { code: 'as', label: 'অসমীয়া (Assamese)' },
  { code: 'te-en', label: 'Telugu + English' },
  { code: 'hi-en', label: 'Hinglish' },
  { code: 'ta-en', label: 'Tamil + English' },
  { code: 'kn-en', label: 'Kannada + English' },
];

const TTS_LOCALE: Record<string, string> = {
  en: 'en-IN',
  te: 'te-IN',
  'te-en': 'te-IN',
  hi: 'hi-IN',
  'hi-en': 'hi-IN',
  ta: 'ta-IN',
  'ta-en': 'ta-IN',
  kn: 'kn-IN',
  'kn-en': 'kn-IN',
  ml: 'ml-IN',
  bn: 'bn-IN',
  mr: 'mr-IN',
  gu: 'gu-IN',
  pa: 'pa-IN',
  or: 'or-IN',
  as: 'as-IN',
};

const QUICK_PROMPTS = [
  { label: 'Biryani', text: 'Want biryani' },
  { label: 'Spicy Veg <₹300', text: 'I want something spicy veg under ₹300 without peanuts.' },
  { label: 'తెలుగు', text: 'నాకు ₹300 లోపు స్పైసీ వెజ్ ఫుడ్ కావాలి, వేరుశెనగ వద్దు.' },
  { label: 'Hinglish', text: 'Mujhe kuch spicy vegetarian chahiye under 300 rupees.' },
];

const EMPTY_CART: CartState = {
  items: [],
  item_count: 0,
  subtotal: 0,
  delivery_fee: 0,
  packaging_fee: 0,
  taxes: 0,
  total: 0,
};

export default function App() {
  const [token, setToken] = useState<string>('');
  const [authReady, setAuthReady] = useState<boolean>(false);
  const [userName, setUserName] = useState<string>('');
  const [userEmail, setUserEmail] = useState<string>('');
  const [sessionId, setSessionId] = useState<string>('');
  const [diet, setDiet] = useState<'veg' | 'jain' | 'eggetarian' | 'nonveg'>('veg');
  const [allergensText, setAllergensText] = useState<string>('peanuts');
  const [city, setCity] = useState<string>('Hyderabad');
  const [budget, setBudget] = useState<number>(500);

  const [selectedLang, setSelectedLang] = useState<string>('auto');
  const [activeLang, setActiveLang] = useState<string>('en');
  const [ttsEnabled, setTtsEnabled] = useState<boolean>(false);
  const [ttsVolume, setTtsVolume] = useState<number>(0.9);
  const [voiceState, setVoiceState] = useState<VoiceState>('Idle');

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputText, setInputText] = useState<string>('');
  const [transcriptPreview, setTranscriptPreview] = useState<string>('');
  const [sttNotice, setSttNotice] = useState<string>('');
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [isTranscribing, setIsTranscribing] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [cartBusy, setCartBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [toastMsg, setToastMsg] = useState<string>('');

  const [cart, setCart] = useState<CartState>(EMPTY_CART);
  const [pendingConf, setPendingConf] = useState<{
    confirmation_id: string;
    total: number;
    eta_minutes: number;
    requires_high_value_confirmation: boolean;
  } | null>(null);
  const [highValueChecked, setHighValueChecked] = useState<boolean>(false);
  const [orders, setOrders] = useState<OrderState[]>([]);

  // Developer / Debug panel & Mobile Cart drawer
  const [showDebug, setShowDebug] = useState<boolean>(false);
  const [mobileCartOpen, setMobileCartOpen] = useState<boolean>(false);
  const [activeCompareGroups, setActiveCompareGroups] = useState<ComparisonGroup[] | null>(null);

  // Interactive card filters
  const [filterDiet, setFilterDiet] = useState<string>('all');
  const [filterMaxPrice, setFilterMaxPrice] = useState<string>('');
  const [filterMaxEta, setFilterMaxEta] = useState<string>('');
  const [sortBy, setSortBy] = useState<'relevance' | 'price_asc' | 'eta_asc'>('relevance');

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const latestChatSeqRef = useRef<number>(0);

  const showToast = (msg: string) => {
    setToastMsg(msg);
    setTimeout(() => setToastMsg(''), 3000);
  };

  const applyUserSession = (newToken: string, prof: Record<string, unknown>) => {
    setToken(newToken);
    localStorage.setItem('tg_token', newToken);
    setUserName(String(prof.name || 'Guest'));
    setUserEmail(String(prof.email || ''));
    setDiet((prof.diet as typeof diet) || 'veg');
    setAllergensText(Array.isArray(prof.allergens) ? prof.allergens.join(', ') : '');
    setCity(String(prof.city || 'Hyderabad'));
    setBudget(Number(prof.budget || 500));
    setMessages([
      {
        role: 'assistant',
        text: `Namaste${prof.name ? ` ${prof.name}` : ''}! I am Twiggy Genie. Active safety profile: ${String(prof.diet || 'veg').toUpperCase()}, Budget ₹${prof.budget || 500}${Array.isArray(prof.allergens) && prof.allergens.length ? `, Avoiding: ${prof.allergens.join(', ')}` : ''}.`,
        lang: String(prof.preferred_language || 'en'),
      },
    ]);
  };

  const handleLogout = async () => {
    if (token) {
      await fetch(apiUrl('/api/auth/logout'), {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
      }).catch(() => {});
    }
    localStorage.removeItem('tg_token');
    localStorage.removeItem('tg_session_id');
    setToken('');
    setSessionId('');
    setCart(EMPTY_CART);
    setOrders([]);
    setPendingConf(null);
    setMessages([]);
  };

  const handleSaveProfile = async () => {
    if (!token) return;
    setErrorMsg('');
    const allergens = allergensText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const res = await fetch(apiUrl('/api/auth/profile'), {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ city, diet, allergens, budget }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setErrorMsg(data.detail || 'Could not update profile.');
      return;
    }
    showToast('Profile updated');
  };

  useEffect(() => {
    const restore = async () => {
      const savedToken = localStorage.getItem('tg_token');
      const savedSid = localStorage.getItem('tg_session_id') || '';
      if (!savedToken) {
        setAuthReady(true);
        return;
      }
      try {
        const profRes = await fetch(apiUrl('/api/auth/profile'), { headers: { Authorization: `Bearer ${savedToken}` } });
        if (!profRes.ok) {
          localStorage.removeItem('tg_token');
          setAuthReady(true);
          return;
        }
        const prof = await profRes.json();
        setSessionId(savedSid);
        applyUserSession(savedToken, prof);

        const [cartRes, ordRes] = await Promise.all([
          fetch(apiUrl('/api/cart'), { headers: { Authorization: `Bearer ${savedToken}` } }),
          fetch(apiUrl('/api/orders'), { headers: { Authorization: `Bearer ${savedToken}` } }),
        ]);
        if (cartRes.ok) setCart(await cartRes.json());
        if (ordRes.ok) {
          const ordData = await ordRes.json();
          setOrders(ordData.orders || []);
        }
      } catch {
        localStorage.removeItem('tg_token');
      } finally {
        setAuthReady(true);
      }
    };
    restore();
  }, []);

  const speakText = (text: string, lang: string) => {
    if (!ttsEnabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const sanitized = text.replace(/conf_[A-Za-z0-9_-]+/g, 'your confirmation code');
    const utter = new SpeechSynthesisUtterance(sanitized);
    utter.lang = TTS_LOCALE[lang] || 'en-IN';
    utter.volume = ttsVolume;
    utter.onstart = () => setVoiceState('Speaking response');
    utter.onend = () => setVoiceState('Idle');
    utter.onerror = () => setVoiceState('Idle');
    window.speechSynthesis.speak(utter);
  };

  const stopSpeaking = () => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setVoiceState('Idle');
  };

  const mutateCart = async (dishId: string, quantity: number, restaurantId?: string, dishName?: string) => {
    if (!token || cartBusy) return;
    setCartBusy(true);
    setErrorMsg('');
    setVoiceState('Executing tool');
    try {
      const res = await fetch(apiUrl('/api/cart/add'), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ dish_id: dishId, quantity, restaurant_id: restaurantId }),
      });
      const data = await res.json();
      if (!res.ok) {
        setErrorMsg(data.detail || 'Could not update cart.');
        setVoiceState('Error');
        return;
      }
      setCart(data);
      setPendingConf(null);
      if (dishName) {
        showToast(quantity > 0 ? `Updated ${dishName} in cart` : `Removed ${dishName} from cart`);
      }
      setVoiceState('Idle');
    } catch {
      setErrorMsg('Network error updating cart.');
      setVoiceState('Error');
    } finally {
      setCartBusy(false);
    }
  };

  const sendMessage = async (
    textToSend: string,
    extra?: { confirmation_id?: string; high_value_confirmed?: boolean },
  ) => {
    if (!textToSend.trim() || !token || isLoading) return;
    const reqSeq = ++latestChatSeqRef.current;
    setIsLoading(true);
    setErrorMsg('');
    setVoiceState('Understanding request');
    const userMsg: ChatMessage = { role: 'user', text: textToSend, lang: selectedLang };
    // Clear previous recommendation cards immediately so stale biryani cards disappear on a new search
    setMessages((prev) => [
      ...prev.map((m) => (m.dishes?.length ? { ...m, dishes: [], comparisonGroups: [] } : m)),
      userMsg,
    ]);

    try {
      setVoiceState('Executing tool');
      const res = await fetch(apiUrl('/api/chat'), {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          message: textToSend,
          session_id: sessionId || undefined,
          language: selectedLang,
          confirmation_id: extra?.confirmation_id,
          high_value_confirmed: extra?.high_value_confirmed ?? false,
        }),
      });
      const data = await res.json();
      if (reqSeq !== latestChatSeqRef.current) {
        return; // Ignore stale response from an older request
      }
      if (!res.ok) {
        setErrorMsg(data.detail || 'Request failed');
        setVoiceState('Error');
      } else {
        setSessionId(data.session_id);
        localStorage.setItem('tg_session_id', data.session_id);
        setActiveLang(data.response_language);
        setCart(data.cart);
        if (data.pending_confirmation) {
          setPendingConf({
            confirmation_id: data.pending_confirmation.confirmation_id,
            total: data.pending_confirmation.summary.total,
            eta_minutes: data.pending_confirmation.eta_minutes,
            requires_high_value_confirmation: data.pending_confirmation.requires_high_value_confirmation,
          });
          setHighValueChecked(false);
        } else if (extra?.confirmation_id) {
          setPendingConf(null);
        }
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            text: data.reply,
            lang: data.response_language,
            dishes: data.recommended_dishes || [],
            comparisonGroups: data.comparison_groups || [],
            constraints: data.normalized_constraints,
            toolCalls: data.tool_calls || [],
          },
        ]);
        setVoiceState('Idle');
        speakText(data.reply, data.response_language);

        const ordRes = await fetch(apiUrl('/api/orders'), { headers: { Authorization: `Bearer ${token}` } });
        if (ordRes.ok) {
          const ordData = await ordRes.json();
          setOrders(ordData.orders || []);
        }
      }
    } catch {
      setErrorMsg('Network error communicating with Twiggy Genie backend.');
      setVoiceState('Error');
    } finally {
      setIsLoading(false);
      setInputText('');
      setTranscriptPreview('');
    }
  };

  const toggleRecording = async () => {
    if (isTranscribing) return;
    if (isRecording) {
      try {
        mediaRecorderRef.current?.requestData?.();
      } catch {
        // Ignore
      }
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      return;
    }

    setErrorMsg('');
    setSttNotice('');
    setVoiceState('Requesting microphone permission');

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      setErrorMsg('Microphone recording requires localhost or HTTPS.');
      setVoiceState('Error');
      return;
    }
    if (typeof MediaRecorder === 'undefined') {
      setErrorMsg('MediaRecorder API is unavailable in this browser.');
      setVoiceState('Error');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, sampleRate: 16000, echoCancellation: true, noiseSuppression: true },
      });
      const mimeType = pickSupportedMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onerror = () => {
        stream.getTracks().forEach((t) => t.stop());
        setIsRecording(false);
        setVoiceState('Error');
        setErrorMsg('Audio recording failed due to a MediaRecorder error.');
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (chunksRef.current.length === 0) {
          setVoiceState('Error');
          setErrorMsg('No audio was captured. Please speak longer and try again.');
          return;
        }
        const rawBlob = new Blob(chunksRef.current, { type: recorder.mimeType || mimeType || 'audio/webm' });
        if (rawBlob.size === 0) {
          setVoiceState('Error');
          setErrorMsg('Recorded audio is empty.');
          return;
        }

        setIsTranscribing(true);
        setVoiceState('Processing speech');
        try {
          const encoded = await encodeWav16kMono(rawBlob).catch(() => ({
            blob: rawBlob,
            filename: 'recording.webm',
            durationSec: 0,
            sampleRate: 0,
            channels: 1,
          }));

          const form = new FormData();
          form.append('audio', encoded.blob, encoded.filename);
          form.append('language', selectedLang);

          const res = await fetch(apiUrl('/api/voice/transcribe'), {
            method: 'POST',
            headers: { Authorization: `Bearer ${token}` },
            body: form,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) {
            setErrorMsg(data.detail || `Voice transcription failed (HTTP ${res.status}).`);
            setVoiceState('Error');
            return;
          }
          setTranscriptPreview(data.transcript || '');
          const notes: string[] = [];
          if (data.low_confidence) {
            notes.push('Low transcription confidence — please review and correct before sending.');
          }
          if (data.code_mixed_warning) notes.push(data.code_mixed_warning);
          if (data.model_used) {
            notes.push(`Model: ${data.model_used} (${Math.round((data.transcription_confidence ?? data.confidence ?? 0) * 100)}%)`);
          }
          setSttNotice(notes.join(' • '));
          setVoiceState(data.transcript ? 'Idle' : 'Error');
        } catch {
          setErrorMsg('Network error uploading audio to transcription service.');
          setVoiceState('Error');
        } finally {
          setIsTranscribing(false);
        }
      };
      recorder.start(250);
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
      setVoiceState('Listening');
    } catch {
      setErrorMsg('Microphone permission denied or unavailable.');
      setVoiceState('Error');
    }
  };

  const advanceOrder = async (orderId: string) => {
    const res = await fetch(apiUrl(`/api/orders/${orderId}/advance`), {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.ok) {
      const updated = await res.json();
      setOrders((prev) => prev.map((o) => (o.order_id === orderId ? updated : o)));
      speakText(`Order ${orderId} is now ${updated.status}`, activeLang);
    }
  };

  const clearCart = async () => {
    const res = await fetch(apiUrl('/api/cart/clear'), {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.ok) {
      setCart(await res.json());
      setPendingConf(null);
      showToast('Cart cleared');
    }
  };

  const cartQtyMap = useMemo(() => {
    const map: Record<string, number> = {};
    for (const item of cart.items) {
      map[item.dish_id] = item.quantity;
    }
    return map;
  }, [cart.items]);

  const filterAndSortDishes = (dishes: RecommendedDish[]) => {
    let list = dishes.filter((d) => {
      if (filterDiet !== 'all' && d.diet !== filterDiet) return false;
      if (filterMaxPrice && d.price > Number(filterMaxPrice)) return false;
      if (filterMaxEta && d.eta_minutes > Number(filterMaxEta)) return false;
      return true;
    });
    if (sortBy === 'price_asc') list = [...list].sort((a, b) => a.price - b.price);
    if (sortBy === 'eta_asc') list = [...list].sort((a, b) => a.eta_minutes - b.eta_minutes);
    return list;
  };

  const lastAssistantMsg = [...messages].reverse().find((m) => m.role === 'assistant');

  const renderCartAndOrders = () => (
    <div className="space-y-4">
      <div className="rounded-3xl bg-white p-5 shadow-sm border border-orange-100">
        <div className="flex items-center justify-between mb-3">
          <h2 className="flex items-center gap-2 font-bold text-slate-900">
            <ShoppingCart className="h-4 w-4 text-orange-500" /> Live Cart
          </h2>
          {cart.items.length > 0 && (
            <button onClick={clearCart} className="text-xs text-rose-600 hover:underline flex items-center gap-1">
              <Trash2 className="h-3 w-3" /> Clear
            </button>
          )}
        </div>

        {cart.items.length === 0 ? (
          <p className="text-xs text-slate-400 py-4 text-center">Your cart is empty. Add a dish from the cards or ask Genie!</p>
        ) : (
          <div className="space-y-3 text-sm">
            <p className="text-xs font-semibold text-orange-700 bg-orange-50 px-2.5 py-1 rounded-lg inline-block">
              {cart.restaurant_name}
            </p>
            <div className="space-y-2.5">
              {cart.items.map((item) => (
                <div key={item.dish_id} className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <p className="font-medium text-slate-800 truncate">{item.dish_name}</p>
                    <p className="text-[11px] text-slate-400">₹{item.price} each</p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <div className="inline-flex items-center gap-1 rounded-lg border border-orange-200 bg-orange-50 px-1.5 py-0.5">
                      <button
                        disabled={cartBusy}
                        onClick={() => mutateCart(item.dish_id, -1, item.restaurant_id, item.dish_name)}
                        className="p-0.5 text-orange-700 hover:bg-orange-100 rounded"
                      >
                        <Minus className="h-3 w-3" />
                      </button>
                      <span className="text-xs font-bold px-1">{item.quantity}</span>
                      <button
                        disabled={cartBusy}
                        onClick={() => mutateCart(item.dish_id, 1, item.restaurant_id, item.dish_name)}
                        className="p-0.5 text-orange-700 hover:bg-orange-100 rounded"
                      >
                        <Plus className="h-3 w-3" />
                      </button>
                    </div>
                    <span className="font-semibold w-12 text-right">₹{item.price * item.quantity}</span>
                  </div>
                </div>
              ))}
            </div>

            <div className="border-t border-slate-100 pt-3 text-xs text-slate-600 space-y-1.5">
              <div className="flex justify-between"><span>Subtotal</span><span>₹{cart.subtotal}</span></div>
              <div className="flex justify-between"><span>Delivery Fee</span><span>₹{cart.delivery_fee}</span></div>
              <div className="flex justify-between"><span>Packaging</span><span>₹{cart.packaging_fee ?? 0}</span></div>
              <div className="flex justify-between"><span>Taxes (5%)</span><span>₹{cart.taxes}</span></div>
              <div className="flex justify-between text-sm font-bold text-slate-900 pt-1 border-t border-slate-100">
                <span>Payable Total</span><span>₹{cart.total}</span>
              </div>
            </div>

            <button
              onClick={() => sendMessage('preview order')}
              disabled={isLoading}
              className="mt-2 w-full rounded-xl bg-slate-900 py-2.5 text-xs font-semibold text-white hover:bg-slate-800 transition"
            >
              Preview Order & Checkout
            </button>
          </div>
        )}

        {pendingConf && (
          <div className="mt-4 rounded-2xl bg-emerald-50 border border-emerald-200 p-3.5 space-y-2 text-xs">
            <p className="font-bold text-emerald-900">Checkout Preview Ready</p>
            <p className="text-emerald-800">Payable: ₹{pendingConf.total} • ETA: {pendingConf.eta_minutes} mins</p>
            {pendingConf.requires_high_value_confirmation && (
              <label className="flex items-start gap-2 text-amber-800 font-medium">
                <input
                  type="checkbox"
                  checked={highValueChecked}
                  onChange={(e) => setHighValueChecked(e.target.checked)}
                />
                <span>Order exceeds ₹2,000. I explicitly confirm placing this high-value order.</span>
              </label>
            )}
            <button
              disabled={pendingConf.requires_high_value_confirmation && !highValueChecked}
              onClick={() =>
                sendMessage('confirm order', {
                  confirmation_id: pendingConf.confirmation_id,
                  high_value_confirmed: highValueChecked,
                })
              }
              className="w-full rounded-xl bg-emerald-600 py-2 font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
            >
              Confirm & Place Order
            </button>
          </div>
        )}
      </div>

      {/* Live Orders */}
      <div className="rounded-3xl bg-white p-5 shadow-sm border border-orange-100">
        <h2 className="flex items-center gap-2 font-bold text-slate-900 mb-3">
          <CheckCircle2 className="h-4 w-4 text-emerald-500" /> Orders
        </h2>
        {orders.length === 0 ? (
          <p className="text-xs text-slate-400">No orders placed yet.</p>
        ) : (
          <div className="space-y-3">
            {orders.map((ord) => (
              <div key={ord.order_id} className="rounded-2xl border border-orange-100 bg-orange-50/40 p-3 text-xs space-y-1.5">
                <div className="flex justify-between font-bold">
                  <span>{ord.order_id}</span>
                  <span className="text-orange-600">{ord.status}</span>
                </div>
                <p className="text-slate-600">{ord.restaurant_name} • ₹{ord.total} • ETA {ord.eta_minutes}m</p>
                {ord.status !== 'DELIVERED' && ord.status !== 'CANCELLED' && (
                  <button
                    onClick={() => advanceOrder(ord.order_id)}
                    className="w-full rounded-xl bg-white border border-orange-200 py-1.5 font-medium text-slate-700 hover:bg-orange-50"
                  >
                    Simulate Next Status
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );

  if (!authReady) {
    return <div className="min-h-screen flex items-center justify-center text-sm text-slate-500">Loading...</div>;
  }

  if (!token) {
    return <AuthGate onAuthenticated={applyUserSession} />;
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-orange-50 via-[#FFFBF5] to-amber-50 p-3 md:p-6 pb-24 lg:pb-6">
      <div className="mx-auto max-w-7xl space-y-4">
        {/* Top Bar */}
        <header className="flex flex-wrap items-center justify-between gap-3 rounded-3xl bg-white p-4 shadow-sm border border-orange-100">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-orange-500 to-amber-500 text-white font-bold text-xl shadow-sm">
              G
            </div>
            <div>
              <h1 className="text-lg md:text-xl font-bold text-slate-900">Twiggy Genie 2.0</h1>
              <p className="text-xs text-slate-500">Voice-First Multilingual AI Food Ordering</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`rounded-full px-3 py-1 text-xs font-semibold ${
                voiceState === 'Error'
                  ? 'bg-rose-100 text-rose-700'
                  : voiceState === 'Listening'
                  ? 'bg-red-100 text-red-700 animate-pulse'
                  : voiceState === 'Idle'
                  ? 'bg-slate-100 text-slate-600'
                  : 'bg-amber-100 text-amber-800'
              }`}
            >
              Voice: {voiceState}
            </span>

            <div className="flex items-center gap-1.5 rounded-xl border border-orange-200 bg-orange-50/50 px-2.5 py-1.5 text-xs">
              <Globe className="h-3.5 w-3.5 text-orange-500" />
              <select
                aria-label="Language Selector"
                value={selectedLang}
                onChange={(e) => setSelectedLang(e.target.value)}
                className="bg-transparent font-medium text-slate-700 focus:outline-none"
              >
                {LANGUAGE_OPTIONS.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-center gap-1.5 rounded-xl border border-slate-200 px-2.5 py-1 text-xs">
              <button
                onClick={() => setTtsEnabled(!ttsEnabled)}
                className="flex items-center gap-1 font-medium text-slate-700"
                title="Toggle Speech Output"
              >
                {ttsEnabled ? <Volume2 className="h-4 w-4 text-emerald-600" /> : <VolumeX className="h-4 w-4 text-slate-400" />}
                <span>{ttsEnabled ? 'TTS On' : 'TTS Off'}</span>
              </button>
              {ttsEnabled && (
                <>
                  <input
                    type="range"
                    min="0.1"
                    max="1"
                    step="0.1"
                    value={ttsVolume}
                    onChange={(e) => setTtsVolume(Number(e.target.value))}
                    className="w-14 accent-orange-500"
                    aria-label="TTS Volume"
                  />
                  {voiceState === 'Speaking response' && (
                    <button onClick={stopSpeaking} className="text-rose-600" title="Stop Speaking">
                      <Square className="h-3 w-3 fill-rose-600" />
                    </button>
                  )}
                </>
              )}
            </div>

            <button
              onClick={() => setShowDebug(!showDebug)}
              className="flex items-center gap-1 rounded-xl border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
            >
              <Terminal className="h-3.5 w-3.5" /> Debug
            </button>

            <button
              onClick={handleLogout}
              className="flex items-center gap-1 rounded-xl border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100"
              title="Logout"
            >
              <LogOut className="h-3.5 w-3.5" /> Logout
            </button>
          </div>
        </header>

        {/* Profile Bar */}
        <section className="flex flex-wrap items-end gap-3 rounded-3xl bg-white p-4 shadow-sm border border-orange-100 text-xs">
          <div className="mr-2">
            <span className="block font-bold text-slate-800">{userName || 'Guest'}</span>
            {userEmail && <span className="text-[11px] text-slate-400">{userEmail}</span>}
          </div>
          <div>
            <label className="block font-medium text-slate-500">Diet</label>
            <select
              value={diet}
              onChange={(e) => setDiet(e.target.value as typeof diet)}
              className="mt-1 rounded-xl border border-slate-200 px-2.5 py-1.5"
            >
              <option value="veg">Veg</option>
              <option value="jain">Jain</option>
              <option value="eggetarian">Eggetarian</option>
              <option value="nonveg">Non-Veg</option>
            </select>
          </div>
          <div>
            <label className="block font-medium text-slate-500">Allergens</label>
            <input
              value={allergensText}
              onChange={(e) => setAllergensText(e.target.value)}
              className="mt-1 rounded-xl border border-slate-200 px-2.5 py-1.5 w-36"
              placeholder="peanuts, dairy"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-500">City</label>
            <input
              value={city}
              onChange={(e) => setCity(e.target.value)}
              className="mt-1 rounded-xl border border-slate-200 px-2.5 py-1.5 w-28"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-500">Budget (₹)</label>
            <input
              type="number"
              value={budget}
              onChange={(e) => setBudget(Number(e.target.value))}
              className="mt-1 rounded-xl border border-slate-200 px-2.5 py-1.5 w-24"
            />
          </div>
          <button
            onClick={handleSaveProfile}
            className="flex items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 py-1.5 text-white font-medium hover:bg-slate-800"
          >
            <Save className="h-3.5 w-3.5" /> Save Profile
          </button>
          <div className="ml-auto flex items-center gap-1 text-emerald-700 font-medium">
            <ShieldCheck className="h-4 w-4" /> Safety Guardrails Active • Lang: {activeLang}
          </div>
        </section>

        {errorMsg && (
          <div className="flex items-center gap-2 rounded-2xl bg-rose-50 border border-rose-200 p-3 text-xs text-rose-700">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {toastMsg && (
          <div className="rounded-2xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-md">
            {toastMsg}
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          {/* LEFT: Conversation + Dish Cards */}
          <div className="lg:col-span-2 flex flex-col rounded-3xl bg-white shadow-sm border border-orange-100 min-h-[620px]">
            {/* Quick Prompts & Card Filters */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-orange-100 p-3">
              <div className="flex flex-wrap gap-1.5">
                {QUICK_PROMPTS.map((qp) => (
                  <button
                    key={qp.label}
                    onClick={() => sendMessage(qp.text)}
                    className="rounded-full bg-orange-50 px-3 py-1 text-xs font-medium text-orange-700 hover:bg-orange-100"
                  >
                    {qp.label}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <SlidersHorizontal className="h-3.5 w-3.5 text-slate-400" />
                <select value={filterDiet} onChange={(e) => setFilterDiet(e.target.value)} className="rounded-lg border border-slate-200 px-2 py-1">
                  <option value="all">All Diets</option>
                  <option value="veg">Veg</option>
                  <option value="egg">Egg</option>
                  <option value="nonveg">Non-Veg</option>
                </select>
                <input
                  type="number"
                  placeholder="Max ₹"
                  value={filterMaxPrice}
                  onChange={(e) => setFilterMaxPrice(e.target.value)}
                  className="w-16 rounded-lg border border-slate-200 px-2 py-1"
                />
                <input
                  type="number"
                  placeholder="Max ETA"
                  value={filterMaxEta}
                  onChange={(e) => setFilterMaxEta(e.target.value)}
                  className="w-16 rounded-lg border border-slate-200 px-2 py-1"
                />
                <select value={sortBy} onChange={(e) => setSortBy(e.target.value as typeof sortBy)} className="rounded-lg border border-slate-200 px-2 py-1">
                  <option value="relevance">Relevance</option>
                  <option value="price_asc">Price: Low → High</option>
                  <option value="eta_asc">Fastest ETA</option>
                </select>
              </div>
            </div>

            {/* Messages & Interactive Dish Cards */}
            <div className="flex-1 overflow-y-auto p-4 space-y-4 max-h-[540px]">
              {messages.map((m, idx) => {
                const filteredDishes = m.dishes ? filterAndSortDishes(m.dishes) : [];
                return (
                  <div key={idx} className="space-y-2.5">
                    <div className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                      <div
                        className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm shadow-xs ${
                          m.role === 'user'
                            ? 'bg-orange-500 text-white'
                            : 'bg-orange-50/70 text-slate-800 border border-orange-100'
                        }`}
                      >
                        <p className="whitespace-pre-wrap leading-relaxed">{m.text}</p>
                        {m.toolCalls && m.toolCalls.length > 0 && (
                          <div className="mt-1.5 flex flex-wrap gap-1">
                            {m.toolCalls.map((tc, tIdx) => (
                              <span
                                key={tIdx}
                                className="rounded-full bg-white/80 px-2 py-0.5 text-[10px] font-medium text-orange-800 border border-orange-200"
                              >
                                ✓ {tc.tool}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>

                    {m.comparisonGroups && m.comparisonGroups.length > 0 && (
                      <div className="pl-1">
                        <button
                          onClick={() => setActiveCompareGroups(m.comparisonGroups!)}
                          className="inline-flex items-center gap-1.5 rounded-xl border border-orange-200 bg-orange-50 px-3 py-1.5 text-xs font-semibold text-orange-800 hover:bg-orange-100"
                        >
                          <Scale className="h-3.5 w-3.5" />
                          Compare similar options ({m.comparisonGroups.reduce((s, g) => s + g.options.length, 0)})
                        </button>
                      </div>
                    )}

                    {filteredDishes.length > 0 && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pl-1">
                        {filteredDishes.map((dish) => (
                          <DishCard
                            key={dish.dish_id}
                            dish={dish}
                            cartQty={cartQtyMap[dish.dish_id] || 0}
                            busy={cartBusy}
                            onAdd={(d) => mutateCart(d.dish_id, 1, d.restaurant_id, d.dish_name)}
                            onDelta={(d, delta) => mutateCart(d.dish_id, delta, d.restaurant_id, d.dish_name)}
                          />
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
              {isLoading && <div className="text-xs text-slate-400">Genie is working...</div>}
            </div>

            {/* Collapsible Developer / Debug Panel */}
            {showDebug && lastAssistantMsg && (
              <div className="border-t border-slate-200 bg-slate-900 p-3 text-[11px] font-mono text-slate-200 max-h-44 overflow-y-auto">
                <p className="font-bold text-orange-400 mb-1">Developer Debug Trace (Hidden from normal chat)</p>
                <pre className="whitespace-pre-wrap">
                  {JSON.stringify(
                    {
                      constraints: lastAssistantMsg.constraints,
                      tool_calls: lastAssistantMsg.toolCalls,
                    },
                    null,
                    2,
                  )}
                </pre>
              </div>
            )}

            {/* Voice Transcript Preview */}
            {(transcriptPreview || sttNotice) && (
              <div className="border-t border-amber-200 bg-amber-50 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-amber-900">
                  <span>Voice Transcript Preview (Edit before sending)</span>
                  {sttNotice && <span className="font-normal text-amber-800">{sttNotice}</span>}
                </div>
                <div className="flex gap-2">
                  <input
                    value={transcriptPreview}
                    onChange={(e) => setTranscriptPreview(e.target.value)}
                    placeholder="Edit or type your spoken request..."
                    className="flex-1 rounded-xl border border-amber-300 bg-white px-3 py-1.5 text-sm"
                  />
                  <button
                    disabled={isLoading || isTranscribing || !transcriptPreview.trim()}
                    onClick={() => sendMessage(transcriptPreview)}
                    className="rounded-xl bg-amber-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
                  >
                    Send Transcript
                  </button>
                </div>
              </div>
            )}

            {/* Input Bar */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage(inputText);
              }}
              className="flex items-center gap-2 border-t border-orange-100 p-3"
            >
              <button
                type="button"
                disabled={isTranscribing || !token}
                onClick={toggleRecording}
                className={`rounded-2xl p-2.5 disabled:opacity-50 ${
                  isRecording ? 'bg-red-500 text-white animate-pulse' : 'bg-orange-50 text-orange-600 hover:bg-orange-100'
                }`}
                title="Voice Input (IndicConformer)"
              >
                {isRecording ? <MicOff className="h-5 w-5" /> : <Mic className="h-5 w-5" />}
              </button>
              <input
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Ask Genie for biryani, dosa, spicy veg under ₹300..."
                className="flex-1 rounded-2xl border border-slate-200 px-4 py-2.5 text-sm focus:border-orange-400 focus:outline-none"
              />
              <button
                type="submit"
                disabled={isLoading || !inputText.trim()}
                className="rounded-2xl bg-orange-500 p-2.5 text-white hover:bg-orange-600 disabled:opacity-50"
              >
                <Send className="h-5 w-5" />
              </button>
            </form>
          </div>

          {/* RIGHT: Desktop Live Cart & Orders */}
          <div className="hidden lg:block">{renderCartAndOrders()}</div>
        </div>
      </div>

      {activeCompareGroups && (
        <CompareModal
          groups={activeCompareGroups}
          busy={cartBusy}
          onClose={() => setActiveCompareGroups(null)}
          onSelectVariant={(opt) => {
            mutateCart(opt.dish_id, 1, opt.restaurant_id, opt.dish_name);
            setActiveCompareGroups(null);
          }}
        />
      )}

      {/* Mobile Expandable Cart Bottom Panel */}
      <div className="fixed bottom-0 left-0 right-0 z-40 lg:hidden bg-white border-t border-orange-200 shadow-lg">
        <button
          onClick={() => setMobileCartOpen(!mobileCartOpen)}
          className="flex w-full items-center justify-between px-4 py-3 text-sm font-bold text-slate-900"
        >
          <span className="flex items-center gap-2">
            <ShoppingCart className="h-4 w-4 text-orange-500" />
            Cart ({cart.item_count ?? cart.items.reduce((s, i) => s + i.quantity, 0)} items) • ₹{cart.total}
          </span>
          {mobileCartOpen ? <ChevronDown className="h-4 w-4" /> : <ChevronUp className="h-4 w-4" />}
        </button>
        {mobileCartOpen && <div className="max-h-[70vh] overflow-y-auto p-4 border-t border-orange-100">{renderCartAndOrders()}</div>}
      </div>
    </div>
  );
}
