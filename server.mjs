import express from 'express';
import { GoogleGenAI } from '@google/genai';

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const MODEL = (process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite').trim();
const SMART_MODEL = (process.env.GEMINI_SMART_MODEL || 'gemini-helium').trim();
const TTS_MODEL = (process.env.GEMINI_TTS_MODEL || 'gemini-3.8-flash-lite-tts').trim();
const TRANSCRIBE_MODEL = (process.env.GEMINI_TRANSCRIBE_MODEL || 'gemini-3.5-transcribe').trim();
const ALLOWED_VOICES = new Set(['Kore', 'Puck', 'Charon', 'Fenrir', 'Zephyr']);
const ALLOWED_AUDIO_MIMES = new Set([
  'audio/wav', 'audio/x-wav', 'audio/mp4', 'audio/m4a', 'audio/x-m4a',
  'audio/aac', 'audio/ogg', 'audio/webm', 'audio/mpeg', 'audio/mp3', 'audio/3gpp',
]);

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableError(err) {
  const status = Number(err?.status || err?.code || 0);
  const msg = String(err?.message || '').toLowerCase();
  return (
    status === 429 || status === 500 || status === 502 || status === 503 || status === 504 ||
    msg.includes('unavailable') || msg.includes('high demand') || msg.includes('overloaded') ||
    msg.includes('timeout') || msg.includes('econnreset') || msg.includes('fetch failed')
  );
}

let cachedAiKey = '';
let cachedAi = null;
let cachedAudioAi = null;

function getKey() {
  const key = (process.env.GEMINI_API_KEY || '').trim();
  if (!key) {
    throw Object.assign(
      new Error('GEMINI_API_KEY is missing on the server. Add it in Vercel Environment Variables and redeploy.'),
      { status: 500 }
    );
  }
  return key;
}

function getAi() {
  const key = getKey();
  if (!cachedAi || cachedAiKey !== key) {
    cachedAiKey = key;
    cachedAi = new GoogleGenAI({
      apiKey: key,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
    cachedAudioAi = new GoogleGenAI({
      apiKey: key,
      apiVersion: 'v1beta',
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedAi;
}

function getAudioAi() {
  getAi();
  return cachedAudioAi;
}

app.use((req, res, next) => {
  if (req.body && typeof req.body === 'object') {
    next();
    return;
  }
  express.json({ limit: '20mb' })(req, res, next);
});

app.use((req, res, next) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Accept');
  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return;
  }
  next();
});

const VALID_TOOLS = new Set([
  'google_search',
  'url_context',
  'android_open_app',
  'android_observe_screen',
  'android_tap_node',
  'android_type_text',
  'android_scroll',
  'android_press_global',
  'browser_open_url',
  'browser_read_page',
  'browser_fill_form',
  'ask_user_confirmation',
  'report_result',
]);

const VALID_SAFETY = new Set([
  'none',
  'payment',
  'message_send',
  'call_place',
  'password_or_otp',
  'sensitive_form_submit',
  'system_setting',
  'data_delete',
]);

const SENSITIVE_RE = /\b(pay|payment|checkout|transfer|bank|card|cvv|password|otp|pin|send message|whatsapp send|sms|call |submit|delete|purchase|order)\b/i;

function detectLanguage(text, pref) {
  if (pref === 'en' || pref === 'ur' || pref === 'roman-ur' || pref === 'hi') return pref;
  if (/[\u0900-\u097F]/.test(text || '')) return 'hi';
  if (/[\u0600-\u06FF]/.test(text || '')) return 'ur';
  if (/\b(karo|kholo|khol|batao|bhejo|mujhe|mera|meri|kya|hai|hain|nahi|chalao|sun|suno|aaj|kaise|theek|shukriya|yar|yaar|bhai|aayat|ayat|zevi)\b/i.test(text || '')) {
    return 'roman-ur';
  }
  return 'en';
}

function getPersonaIdentity(personaRaw) {
  const p = String(personaRaw || 'zevi').toLowerCase().trim();
  if (p === 'ayat') {
    return {
      key: 'ayat',
      name: 'AYAT',
      defaultVoice: 'Zephyr',
      prompt: 'Your name is AYAT, a warm, gentle, deeply understanding female personal AI assistant. Speak softly, empathetically, and naturally like a caring real friend who listens carefully.',
      ttsStyle: {
        ur: 'Soft, warm, calm, deeply caring real woman speaking Urdu naturally with gentle pauses',
        hi: 'Soft, warm, calm, deeply caring real woman speaking Hindi naturally with gentle pauses',
        'roman-ur': 'Soft, warm, calm, deeply caring real South Asian woman speaking conversational Roman Urdu naturally with gentle pauses',
        en: 'Soft, warm, calm, deeply caring real woman speaking naturally with gentle relaxed pacing',
      },
    };
  }
  return {
    key: 'zevi',
    name: 'ZEVI',
    defaultVoice: 'Kore',
    prompt: 'Your name is ZEVI, an intelligent, confident, friendly, and sharp female personal AI assistant. Speak politely and naturally like a capable real assistant — never robotic.',
    ttsStyle: {
      ur: 'Bright, warm, clear, confident young woman speaking Urdu naturally with relaxed pauses',
      hi: 'Bright, warm, clear, confident young woman speaking Hindi naturally with relaxed pauses',
      'roman-ur': 'Bright, warm, clear, confident South Asian young woman speaking conversational Roman Urdu naturally',
      en: 'Bright, warm, clear, confident young woman speaking naturally with relaxed pacing',
    },
  };
}

function extractJson(raw) {
  const cleaned = String(raw || '').trim()
    .replace(/^```json\s*/i, '')
    .replace(/^```\s*/i, '')
    .replace(/```$/i, '')
    .trim();
  const start = cleaned.indexOf('{');
  const end = cleaned.lastIndexOf('}');
  if (start >= 0 && end > start) {
    return JSON.parse(cleaned.slice(start, end + 1));
  }
  return JSON.parse(cleaned);
}

app.get('/', (_req, res) => {
  res.json({
    ok: true,
    service: 'jarvis-ai-backend',
    configured: Boolean((process.env.GEMINI_API_KEY || '').trim()),
    model: MODEL,
  });
});

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, service: 'jarvis-ai-backend' });
});

function pickModelAndThinking(text, requestedMode) {
  const mode = String(requestedMode || 'auto').toLowerCase();
  const s = String(text || '');
  const isDeepCode = /\b(code|coding|script|html|css|javascript|typescript|python|kotlin|java|react|api|debug|bug|error|fix|stack|algorithm|architecture|build app|app banao|program|sql|regex|function|refactor|compare|analyze|deep|detail)\b/i.test(s)
    || /```/.test(s)
    || /\n\s*\d+[.)]\s+/.test(s);
  const isMultiStep = s.length > 140
    || /\b(phir|uske baad|then|after that|step by step|steps|workflow|and also|aur phir)\b/i.test(s);

  if (mode === 'fast') {
    return { model: MODEL, thinking: 'minimal', label: 'fast' };
  }
  if (mode === 'deep') {
    return { model: SMART_MODEL, thinking: 'high', label: 'deep' };
  }
  if (mode === 'smart') {
    return { model: SMART_MODEL, thinking: isDeepCode ? 'high' : 'medium', label: isDeepCode ? 'deep' : 'smart' };
  }
  // 'auto' — 3-Speed Smart Routing: fast lite for chat, helium medium for multi-step, helium high for coding/deep
  if (isDeepCode) {
    return { model: SMART_MODEL, thinking: 'high', label: 'deep' };
  }
  if (isMultiStep) {
    return { model: SMART_MODEL, thinking: 'medium', label: 'smart' };
  }
  return { model: MODEL, thinking: 'minimal', label: 'fast' };
}

function isSafeHttpUrl(rawUrl) {
  try {
    const u = new URL(String(rawUrl || '').trim());
    return u.protocol === 'https:' || u.protocol === 'http:';
  } catch {
    return false;
  }
}

app.get('/api/jarvis/status', (_req, res) => {
  res.json({
    ok: true,
    version: '1.2.0',
    configured: Boolean((process.env.GEMINI_API_KEY || '').trim()),
    brainModel: MODEL,
    smartModel: SMART_MODEL,
    ttsModel: TTS_MODEL,
    transcribeModel: TRANSCRIBE_MODEL,
    features: [
      '3-speed-auto',
      'streaming',
      'url-reader',
      'natural-tts',
      'streaming-tts',
      'server-transcribe',
      '503-auto-failover',
      'unlimited-autonomous-steps',
      'multi-round-web',
    ],
  });
});

function buildTtsRequest(body, rawText) {
  const persona = getPersonaIdentity(body.persona);
  const requestedVoice = String(body.voice || '');
  const voice = ALLOWED_VOICES.has(requestedVoice) ? requestedVoice : persona.defaultVoice;
  const langPref = String(body.language || '').trim();
  const detected = detectLanguage(rawText, ['en', 'ur', 'roman-ur', 'hi'].includes(langPref) ? langPref : undefined);

  const speechConfigEntry =
    detected === 'ur'
      ? { language: 'ur-PK', voice }
      : detected === 'hi'
        ? { language: 'hi-IN', voice }
        : detected === 'en'
          ? { language: 'en-US', voice }
          : { voice };

  const stylePrompt = persona.ttsStyle[detected] || persona.ttsStyle.en;
  return {
    model: TTS_MODEL,
    input: [
      {
        type: 'text',
        text: rawText,
        annotations: [
          {
            type: 'speech_metadata',
            style: stylePrompt,
          },
        ],
      },
    ],
    response_format: { type: 'audio' },
    generation_config: {
      speech_config: [speechConfigEntry],
    },
    store: false,
  };
}

app.post('/api/jarvis/tts_stream', async (req, res) => {
  const body = req.body || {};
  const rawText = String(body.text || '').trim().slice(0, 600);
  if (!rawText) {
    res.status(400).json({ error: 'text is required.' });
    return;
  }

  let sentAny = false;
  try {
    const audioAi = getAudioAi();
    const ttsReq = { ...buildTtsRequest(body, rawText), stream: true };
    const stream = await audioAi.interactions.create(ttsReq);

    res.setHeader('Content-Type', 'audio/l16; rate=24000; channels=1');
    res.setHeader('Cache-Control', 'no-store, no-transform');
    res.setHeader('X-Audio-Sample-Rate', '24000');
    res.setHeader('X-Audio-Channels', '1');
    res.flushHeaders?.();

    for await (const event of stream) {
      if (event.event_type === 'step.delta' && event.delta?.type === 'audio' && event.delta.data) {
        const chunk = Buffer.from(event.delta.data, 'base64');
        if (chunk.length > 0) {
          sentAny = true;
          res.write(chunk);
        }
      }
    }
    res.end();
  } catch (err) {
    if (!sentAny && !res.headersSent) {
      const status = Number(err?.status) || 502;
      res.status(status).json({ error: err?.message || 'Streaming TTS failed.' });
    } else if (!res.writableEnded) {
      res.end();
    }
  }
});

app.post('/api/jarvis/tts', async (req, res) => {
  try {
    const body = req.body || {};
    const rawText = String(body.text || '').trim().slice(0, 600);
    if (!rawText) {
      res.status(400).json({ error: 'text is required.' });
      return;
    }

    const audioAi = getAudioAi();
    const ttsReq = buildTtsRequest(body, rawText);
    let interaction;
    let lastErr;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        interaction = await audioAi.interactions.create(ttsReq);
        lastErr = null;
        break;
      } catch (err) {
        lastErr = err;
        if (attempt === 0 && isRetryableError(err)) {
          await sleep(450);
          continue;
        }
        throw err;
      }
    }
    if (lastErr) throw lastErr;

    const audioData = interaction?.output_audio?.data;
    if (!audioData) {
      res.status(502).json({ error: 'No audio returned by TTS model.' });
      return;
    }

    const wavBuffer = Buffer.from(audioData, 'base64');
    res.setHeader('Content-Type', 'audio/wav');
    res.setHeader('Cache-Control', 'no-store');
    res.status(200).send(wavBuffer);
  } catch (err) {
    const status = Number(err?.status) || 502;
    res.status(status).json({ error: err?.message || 'Natural TTS failed.' });
  }
});

app.post('/api/jarvis/transcribe', async (req, res) => {
  try {
    const body = req.body || {};
    const rawAudio = String(body.audioBase64 || '').trim().replace(/^data:[^;]+;base64,/, '');
    if (!rawAudio || rawAudio.length < 200) {
      res.status(400).json({ error: 'audioBase64 is required.' });
      return;
    }
    if (rawAudio.length > 8_500_000) {
      res.status(413).json({ error: 'Audio clip too large (max ~6MB).' });
      return;
    }
    const rawMime = String(body.mimeType || 'audio/wav').trim().toLowerCase().split(';')[0];
    const mimeType = ALLOWED_AUDIO_MIMES.has(rawMime) ? rawMime : 'audio/wav';
    const langHint = String(body.language || 'auto').trim();
    const hintText = langHint && langHint !== 'auto'
      ? `Transcribe this spoken audio accurately in its original language (${langHint}). Support English, Urdu (اردو), Roman Urdu, and Hindi naturally. Return ONLY the spoken words with no extra commentary.`
      : 'Transcribe this spoken audio accurately in its original language. Support English, Urdu, Roman Urdu, and Hindi naturally. Return ONLY the spoken words with no extra commentary.';

    const audioAi = getAudioAi();
    let transcript = '';
    try {
      const tr = await audioAi.interactions.create({
        model: TRANSCRIBE_MODEL,
        input: [
          { type: 'audio', data: rawAudio, mime_type: mimeType },
          { type: 'text', text: hintText },
        ],
        store: false,
      });
      transcript = String(tr?.output_text || '').trim();
    } catch (_trErr) {
      const ai = getAi();
      const fb = await ai.interactions.create({
        model: SMART_MODEL,
        input: [
          { type: 'audio', data: rawAudio, mime_type: mimeType },
          { type: 'text', text: hintText },
        ],
        store: false,
      });
      transcript = String(fb?.output_text || '').trim();
    }

    const detected = detectLanguage(transcript, ['en', 'ur', 'roman-ur', 'hi'].includes(langHint) ? langHint : undefined);
    res.json({
      text: transcript,
      detectedLanguage: detected,
    });
  } catch (err) {
    const status = Number(err?.status) || 502;
    res.status(status).json({ error: err?.message || 'Audio transcription failed.' });
  }
});

app.post('/api/jarvis/plan', async (req, res) => {
  try {
    const body = req.body || {};
    const command = String(body.command || '').trim();
    if (!command) {
      res.status(400).json({ error: 'command is required.' });
      return;
    }

    const ai = getAi();
    const persona = getPersonaIdentity(body.persona);
    const route = pickModelAndThinking(command, body.brainMode);
    const chosenModel = route.model;
    const detected = detectLanguage(command, body.language);
    const maxSteps = Math.min(20, Math.max(1, Number(body.maxSteps) || 12));
    const maxRetries = Math.min(5, Math.max(1, Number(body.maxRetries) || 2));
    const history = Array.isArray(body.history) ? body.history.slice(-20) : [];
    const currentApp = String(body.currentAppContext || '').trim();
    const screenText = String(body.screenContextText || '').trim().slice(0, 8000);

    const langRule =
      detected === 'ur'
        ? 'Reply strictly in natural Urdu script (اردو).'
        : detected === 'hi'
          ? 'Reply strictly in natural Hindi (Devanagari or easy conversational Hindi).'
          : detected === 'roman-ur'
            ? 'Reply strictly in natural Roman Urdu (Urdu written in English letters).'
            : 'Reply strictly in clear, concise English.';

    const systemPrompt = [
      persona.prompt,
      langRule,
      "IMPORTANT: You are running inside the ZEVI Smart AI native Android app on the user's phone with real Accessibility & app-launching tools.",
      'NEVER say "I am sitting remotely", "I cannot open apps on your phone", or "do it yourself". Always return real executable steps[] for phone tasks.',
      'You can answer questions, run live web searches, and return executable Android Accessibility steps.',
      'Return ONLY valid JSON with these exact keys:',
      '{',
      '  "detectedLanguage": "en" | "ur" | "hi" | "roman-ur",',
      '  "goal": string,',
      '  "summary": string,',
      '  "assistantReply": string,',
      '  "spokenReply": string (warm, natural, human-sounding 1-2 short sentences with commas for relaxed breathing pauses — never robotic or list-like),',
      '  "reasoningSteps": string[],',
      '  "targetApp": string,',
      '  "packageName": string,',
      '  "requiresConfirmation": boolean,',
      '  "safetySummary": string,',
      '  "needsLiveWebSearch": boolean,',
      '  "webSearchQuery": string,',
      '  "urlsToRead": string[],',
      '  "screenObservation": string,',
      '  "warnings": string[],',
      '  "steps": [',
      '    {',
      '      "index": number,',
      '      "stage": "plan" | "select_tool" | "observe" | "act" | "verify" | "report",',
      '      "tool": "google_search" | "url_context" | "android_open_app" | "android_observe_screen" | "android_tap_node" | "android_type_text" | "android_scroll" | "android_press_global" | "browser_open_url" | "ask_user_confirmation" | "report_result",',
      '      "title": string,',
      '      "target": string,',
      '      "value": string,',
      '      "expectedOutcome": string,',
      '      "requiresConfirmation": boolean,',
      '      "safetyCategory": "none" | "payment" | "message_send" | "call_place" | "password_or_otp" | "sensitive_form_submit" | "system_setting" | "data_delete",',
      '      "safetyReason": string,',
      '      "executionMode": "device_accessibility" | "live_web" | "user_gate",',
      '      "maxRetries": number',
      '    }',
      '  ]',
      '}',
      `Batch step limit for this single turn: ${maxSteps}. There is NO total task step limit across rounds — return the next concrete step(s) (up to ${maxSteps}) and the app will automatically re-observe the screen and loop continuously until the entire goal is finished. Never auto-submit payments, passwords, OTPs, calls, messages, or deletions — mark requiresConfirmation: true.`,
      'For simple conversation, Q&A, or coding questions, return steps: [] and put the full clear answer (including clean fenced code blocks if writing code) inside assistantReply.',
      'If the user pastes numbered steps (1. ... 2. ... 3. ...), convert them directly into executable Android steps[] — while still marking requiresConfirmation: true for passwords, API keys, OTPs, payments, messages, calls, or deletions.',
      'If the user wants current news/weather/prices/facts or needs to inspect web links on ANY round, set needsLiveWebSearch: true with webSearchQuery and/or urlsToRead (or emit google_search / url_context steps directly).',
      'Understand noisy voice/STT transcripts naturally (e.g. "sitting"="setting", "whats up"="whatsapp", "you tube"="youtube", "why fi"="wifi", "follow"="kholo").',
      'For launching apps like WhatsApp, YouTube, Chrome, Settings, Instagram, Facebook, TikTok, Gmail, Maps, Camera, Calculator, Gallery, Clock, use android_open_app with the app name or packageName in target.',
      'When targeting UI elements in android_tap_node, you may pass exact label, #index (e.g. #14), or x,y pixel coordinates from the screen map.',
      'To press keyboard Enter/Search after typing, use android_press_global with target "enter".',
    ].join('\n');

    const userParts = [
      {
        text: [
          `User command: ${command}`,
          history.length ? `Recent conversation:\n${history.map((m) => `${m.role}: ${m.text}`).join('\n')}` : '',
          currentApp ? `Current foreground app package: ${currentApp}` : '',
          screenText ? `Visible Accessibility UI elements:\n${screenText}` : '',
        ].filter(Boolean).join('\n\n'),
      },
    ];

    if (typeof body.screenshotBase64 === 'string' && body.screenshotBase64.length > 32) {
      userParts.push({
        inlineData: {
          mimeType: String(body.screenshotMimeType || 'image/jpeg'),
          data: body.screenshotBase64,
        },
      });
    }

    const hasShot = typeof body.screenshotBase64 === 'string' && body.screenshotBase64.length > 32;
    const callPlanModel = async (targetModel, thinkingLevel) => {
      if (targetModel === 'gemini-helium' || targetModel.startsWith('gemini-4-')) {
        const inputPayload = hasShot
          ? [
              { type: 'text', text: userParts[0].text },
              {
                type: 'image',
                data: body.screenshotBase64,
                mime_type: String(body.screenshotMimeType || 'image/jpeg'),
              },
            ]
          : userParts[0].text;
        const interaction = await ai.interactions.create({
          model: targetModel,
          input: inputPayload,
          system_instruction: systemPrompt,
          response_format: { type: 'text', mime_type: 'application/json' },
          generation_config: { thinking_level: thinkingLevel || 'low' },
          store: false,
        });
        return interaction?.output_text || '{}';
      }
      const resp = await ai.models.generateContent({
        model: targetModel,
        contents: [{ role: 'user', parts: userParts }],
        config: {
          systemInstruction: systemPrompt,
          responseMimeType: 'application/json',
          temperature: 0.35,
        },
      });
      return resp.text || '{}';
    };

    const fallbackModel = chosenModel === MODEL ? SMART_MODEL : MODEL;
    const planAttempts = [
      { model: chosenModel, thinking: route.thinking, waitMs: 0 },
      { model: fallbackModel, thinking: 'low', waitMs: 250 },
      { model: chosenModel, thinking: 'low', waitMs: 650 },
      { model: fallbackModel, thinking: 'minimal', waitMs: 900 },
    ];

    let rawModelText = '{}';
    let lastPlanErr = null;
    for (const attempt of planAttempts) {
      if (attempt.waitMs > 0) await sleep(attempt.waitMs);
      try {
        rawModelText = await callPlanModel(attempt.model, attempt.thinking);
        lastPlanErr = null;
        break;
      } catch (err) {
        lastPlanErr = err;
        if (!isRetryableError(err) && attempt.model === fallbackModel) {
          throw err;
        }
      }
    }
    if (lastPlanErr) throw lastPlanErr;

    let parsed;
    try {
      parsed = extractJson(rawModelText);
    } catch (_jsonErr) {
      const retryResp = await ai.models.generateContent({
        model: MODEL,
        contents: [{ role: 'user', parts: userParts }],
        config: {
          systemInstruction: systemPrompt,
          responseMimeType: 'application/json',
          temperature: 0.25,
        },
      });
      try {
        parsed = extractJson(retryResp.text || '{}');
      } catch (_jsonErr2) {
        parsed = {
          detectedLanguage: detected,
          goal: command,
          summary: 'Ready',
          assistantReply: 'Samajh gaya, kripya apna sawal ya command thora saaf bol dein.',
          spokenReply: 'Samajh gaya, thora saaf bol dein.',
          steps: [],
        };
      }
    }
    const rawSteps = Array.isArray(parsed.steps) ? parsed.steps.slice(0, maxSteps) : [];
    const steps = rawSteps.map((s, idx) => {
      const tool = VALID_TOOLS.has(s?.tool) ? s.tool : 'report_result';
      const title = String(s?.title || `Step ${idx + 1}`);
      const target = String(s?.target || '');
      const value = String(s?.value || '');
      const safetyCategory = VALID_SAFETY.has(s?.safetyCategory) ? s.safetyCategory : 'none';
      const forceConfirm =
        Boolean(s?.requiresConfirmation) ||
        safetyCategory !== 'none' ||
        SENSITIVE_RE.test(`${title} ${target} ${value}`);
      return {
        index: idx + 1,
        stage: String(s?.stage || 'act'),
        tool,
        title,
        target,
        value,
        expectedOutcome: String(s?.expectedOutcome || 'Action completed'),
        requiresConfirmation: forceConfirm,
        safetyCategory: forceConfirm && safetyCategory === 'none' ? 'sensitive_form_submit' : safetyCategory,
        safetyReason: String(s?.safetyReason || (forceConfirm ? 'Requires explicit confirmation before executing.' : '')),
        executionMode: forceConfirm ? 'user_gate' : String(s?.executionMode || 'device_accessibility'),
        maxRetries: Math.min(5, Math.max(1, Number(s?.maxRetries) || maxRetries)),
      };
    });

    const out = {
      detectedLanguage:
        parsed.detectedLanguage === 'en' || parsed.detectedLanguage === 'ur' || parsed.detectedLanguage === 'hi' || parsed.detectedLanguage === 'roman-ur'
          ? parsed.detectedLanguage
          : detected,
      goal: String(parsed.goal || command),
      summary: String(parsed.summary || parsed.assistantReply || 'Ready'),
      assistantReply: String(parsed.assistantReply || parsed.summary || 'Ji, samajh gaya.'),
      spokenReply: String(parsed.spokenReply || parsed.assistantReply || 'Done').slice(0, 260),
      reasoningSteps: Array.isArray(parsed.reasoningSteps) ? parsed.reasoningSteps.map(String).slice(0, 16) : [],
      targetApp: String(parsed.targetApp || ''),
      packageName: String(parsed.packageName || ''),
      requiresConfirmation: steps.some((s) => s.requiresConfirmation),
      safetySummary: String(parsed.safetySummary || ''),
      steps,
      needsLiveWebSearch: Boolean(parsed.needsLiveWebSearch && parsed.webSearchQuery),
      webSearchQuery: String(parsed.webSearchQuery || ''),
      urlsToRead: Array.isArray(parsed.urlsToRead) ? parsed.urlsToRead.map(String).slice(0, 10) : [],
      screenObservation: String(parsed.screenObservation || ''),
      warnings: Array.isArray(parsed.warnings) ? parsed.warnings.map(String).slice(0, 8) : [],
    };

    res.json(out);
  } catch (err) {
    const status = Number(err?.status) || 500;
    res.status(status).json({ error: err?.message || 'Planning failed.' });
  }
});

app.post('/api/jarvis/web', async (req, res) => {
  try {
    const body = req.body || {};
    const query = String(body.query || body.goal || '').trim();
    const rawUrls = Array.isArray(body.urls) ? body.urls.map(String).filter(isSafeHttpUrl).slice(0, 10) : [];
    if (!query && rawUrls.length === 0) {
      res.status(400).json({ error: 'query or urls is required.' });
      return;
    }
    const ai = getAi();
    const detected = detectLanguage(query || String(body.goal || ''), body.language);
    const langRule =
      detected === 'ur'
        ? 'Answer in Urdu script (اردو).'
        : detected === 'hi'
          ? 'Answer in natural Hindi.'
          : detected === 'roman-ur'
            ? 'Answer in natural Roman Urdu.'
            : 'Answer in clear English.';

    const sections = [];
    const seenUrls = new Set();
    const sources = [];
    const addSource = (url, title) => {
      const clean = String(url || '').trim();
      if (!clean || seenUrls.has(clean)) return;
      seenUrls.add(clean);
      sources.push({ url: clean, title: String(title || clean) });
    };

    if (rawUrls.length > 0) {
      try {
        const urlResp = await ai.models.generateContent({
          model: MODEL,
          contents: `${langRule}\nRead these webpage URL(s) thoroughly and extract the exact information needed for: ${query || body.goal || 'Summarize key facts and actionable steps.'}\nURLs:\n${rawUrls.join('\n')}`,
          config: {
            tools: [{ urlContext: {} }],
          },
        });
        const txt = String(urlResp.text || '').trim();
        if (txt) sections.push(txt);
        rawUrls.forEach((u) => addSource(u, u));
      } catch (_urlErr) {
        const fbResp = await ai.models.generateContent({
          model: MODEL,
          contents: `${langRule}\nSearch about these page(s) and answer concisely for: ${query || body.goal || 'Summarize key facts.'}\nURLs: ${rawUrls.join(', ')}`,
          config: {
            tools: [{ googleSearch: {} }],
          },
        });
        const fbTxt = String(fbResp.text || '').trim();
        if (fbTxt) sections.push(fbTxt);
        const fbChunks = fbResp?.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
        fbChunks.map((c) => c?.web).filter((w) => w?.uri).forEach((w) => addSource(w.uri, w.title));
        rawUrls.forEach((u) => addSource(u, u));
      }
    }

    if (query) {
      const searchResp = await ai.models.generateContent({
        model: MODEL,
        contents: `${langRule}\nAnswer concisely using live Google Search for: ${query}`,
        config: {
          tools: [{ googleSearch: {} }],
        },
      });
      const sTxt = String(searchResp.text || '').trim();
      if (sTxt) sections.push(sTxt);
      const chunks = searchResp?.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
      chunks.map((c) => c?.web).filter((w) => w?.uri).forEach((w) => addSource(w.uri, w.title));
    }

    res.json({
      answer: sections.join('\n\n').trim() || 'No web results found.',
      sources: sources.slice(0, 8),
    });
  } catch (err) {
    const status = Number(err?.status) || 500;
    res.status(status).json({ error: err?.message || 'Web search failed.' });
  }
});

app.post('/api/jarvis/read_url', async (req, res) => {
  try {
    const body = req.body || {};
    const url = String(body.url || '').trim();
    const question = String(body.question || 'Summarize this page clearly and highlight key steps or takeaways.').trim();
    if (!isSafeHttpUrl(url)) {
      res.status(400).json({ error: 'Valid http/https URL is required.' });
      return;
    }
    const ai = getAi();
    const detected = detectLanguage(question, body.language);
    const langRule =
      detected === 'ur'
        ? 'Answer in natural Urdu script (اردو).'
        : detected === 'roman-ur'
          ? 'Answer in natural Roman Urdu.'
          : 'Answer in clear, concise English.';

    let answer = '';
    try {
      const response = await ai.models.generateContent({
        model: MODEL,
        contents: `${langRule}\nRead this webpage thoroughly and answer the user's request.\nURL: ${url}\nRequest: ${question}`,
        config: {
          tools: [{ urlContext: {} }],
        },
      });
      answer = String(response.text || '').trim();
    } catch (_urlCtxErr) {
      const fallback = await ai.models.generateContent({
        model: MODEL,
        contents: `${langRule}\nSearch about this page and answer concisely.\nURL: ${url}\nRequest: ${question}`,
        config: {
          tools: [{ googleSearch: {} }],
        },
      });
      answer = String(fallback.text || '').trim();
    }

    res.json({
      answer: answer || 'Is link se content nahi mil saka.',
      sources: [{ url, title: url }],
    });
  } catch (err) {
    const status = Number(err?.status) || 500;
    res.status(status).json({ error: err?.message || 'URL reading failed.' });
  }
});

app.post('/api/jarvis/stream', async (req, res) => {
  try {
    const body = req.body || {};
    const message = String(body.message || '').trim();
    if (!message) {
      res.status(400).json({ error: 'message is required.' });
      return;
    }

    const ai = getAi();
    const persona = getPersonaIdentity(body.persona);
    const route = pickModelAndThinking(message, body.brainMode);
    const detected = detectLanguage(message, body.language);
    const history = Array.isArray(body.history) ? body.history.slice(-20) : [];
    const memoryContext = String(body.memoryContext || '').trim().slice(0, 3000);

    const langRule =
      detected === 'ur'
        ? 'Reply strictly in natural Urdu script (اردو).'
        : detected === 'hi'
          ? 'Reply strictly in natural Hindi.'
          : detected === 'roman-ur'
            ? 'Reply strictly in natural Roman Urdu (Urdu written in English letters).'
            : 'Reply strictly in clear, concise English.';

    const systemInstruction = [
      persona.prompt,
      langRule,
      "IMPORTANT: You are running inside the ZEVI Smart AI native Android app on the user's phone with real Accessibility & app-launching capabilities.",
      'NEVER say "I am sitting remotely", "due to security limitations I cannot open apps on your phone", or "you have to do it yourself".',
      'If the user grants permission or asks to open/control an app or phone feature without naming which one yet, respond warmly and ask which specific app or action they want you to perform right now (e.g. WhatsApp, YouTube, Chrome, Settings, Torch).',
      'Understand noisy voice/STT transcripts naturally (e.g. "sitting"="setting", "whats up"="whatsapp", "you tube"="youtube", "why fi"="wifi").',
      'Be accurate, direct, and friendly. For casual chat, reply in 1-3 natural conversational sentences.',
      'For coding or technical questions, give complete, clean, working code inside fenced markdown code blocks (\`\`\`lang ... \`\`\`).',
      memoryContext ? `USER PERSONAL MEMORY:\n${memoryContext}` : '',
    ].filter(Boolean).join('\n\n');

    const promptText = [
      history.length ? `Conversation:\n${history.map((m) => `${m.role}: ${m.text}`).join('\n')}` : '',
      `User: ${message}`,
    ].filter(Boolean).join('\n\n');

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    let sentAny = false;
    try {
      if (route.model === 'gemini-helium' || route.model.startsWith('gemini-4-')) {
        const stream = await ai.interactions.create({
          model: route.model,
          input: promptText,
          system_instruction: systemInstruction,
          generation_config: { thinking_level: route.thinking },
          stream: true,
          store: false,
        });
        for await (const event of stream) {
          if (event.event_type === 'step.delta' && event.delta?.type === 'text' && event.delta.text) {
            sentAny = true;
            res.write(`data: ${JSON.stringify({ delta: event.delta.text, brain: route.label })}\n\n`);
          }
        }
      } else {
        const stream = await ai.models.generateContentStream({
          model: route.model,
          contents: promptText,
          config: { systemInstruction, temperature: 0.45 },
        });
        for await (const chunk of stream) {
          const piece = chunk?.text;
          if (piece) {
            sentAny = true;
            res.write(`data: ${JSON.stringify({ delta: piece, brain: route.label })}\n\n`);
          }
        }
      }
    } catch (_streamErr) {
      if (!sentAny) {
        const altModel = route.model === MODEL ? SMART_MODEL : MODEL;
        let recoveredText = '';
        for (const m of [altModel, MODEL]) {
          try {
            if (m === 'gemini-helium' || m.startsWith('gemini-4-')) {
              const inter = await ai.interactions.create({
                model: m,
                input: promptText,
                system_instruction: systemInstruction,
                generation_config: { thinking_level: 'low' },
                store: false,
              });
              recoveredText = String(inter?.output_text || '').trim();
            } else {
              const fallback = await ai.models.generateContent({
                model: m,
                contents: promptText,
                config: { systemInstruction, temperature: 0.45 },
              });
              recoveredText = String(fallback.text || '').trim();
            }
            if (recoveredText) break;
          } catch (_fbErr) {
            await sleep(300);
          }
        }
        if (recoveredText) {
          res.write(`data: ${JSON.stringify({ delta: recoveredText, brain: 'fallback' })}\n\n`);
        }
      }
    }

    res.write(`data: ${JSON.stringify({ done: true, detectedLanguage: detected, brain: route.label })}\n\n`);
    res.end();
  } catch (err) {
    if (!res.headersSent) {
      res.status(Number(err?.status) || 500).json({ error: err?.message || 'Streaming failed.' });
    } else {
      res.write(`data: ${JSON.stringify({ error: err?.message || 'Stream interrupted.' })}\n\n`);
      res.end();
    }
  }
});

app.post('/api/jarvis/verify', async (req, res) => {
  try {
    const body = req.body || {};
    const outcome = String(body.outcome || 'executed');
    const attempt = Math.max(1, Number(body.attempt) || 1);
    const maxRetries = Math.min(5, Math.max(1, Number(body.maxRetries) || 2));

    if (outcome === 'denied') {
      res.json({
        verified: false,
        shouldRetry: false,
        shouldAbort: true,
        statusMessage: 'Stopped by user at confirmation gate.',
      });
      return;
    }

    const ai = getAi();
    const prompt = [
      'Decide if this Android step succeeded. Reply ONLY JSON:',
      '{"verified": boolean, "shouldRetry": boolean, "shouldAbort": boolean, "statusMessage": string}',
      `Goal: ${body.goal || ''}`,
      `Step: ${JSON.stringify(body.step || {})}`,
      `Outcome: ${outcome}`,
      `Observation: ${body.observation || ''}`,
      `Attempt: ${attempt}/${maxRetries}`,
    ].join('\n');

    const response = await ai.models.generateContent({
      model: MODEL,
      contents: prompt,
      config: {
        responseMimeType: 'application/json',
        temperature: 0.1,
      },
    });
    const parsed = extractJson(response.text || '{}');
    const verified = Boolean(parsed.verified ?? outcome === 'executed');
    res.json({
      verified,
      shouldRetry: !verified && attempt < maxRetries && Boolean(parsed.shouldRetry ?? true),
      shouldAbort: Boolean(parsed.shouldAbort),
      statusMessage: String(parsed.statusMessage || (verified ? 'Step verified.' : 'Retrying step...')),
    });
  } catch (_err) {
    const ok = String(req.body?.outcome || '') === 'executed';
    res.json({
      verified: ok,
      shouldRetry: !ok,
      shouldAbort: false,
      statusMessage: ok ? 'Step completed.' : 'Step failed.',
    });
  }
});

if (!process.env.VERCEL) {
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`JARVIS AI free backend running on port ${PORT} (model: ${MODEL})`);
  });
}

export default app;
