import 'dotenv/config';
import express, {type Request, type Response} from 'express';
import {GoogleGenAI} from '@google/genai';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import {fileURLToPath} from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';
// Fast free-tier model with minimal/no thinking (~0.5-1.0s latency)
const TEXT_MODEL = 'gemini-3.5-flash-lite';
// Try Gemini TTS models in order (v1beta required) with instant 429 cooldown so replies never hang
const TTS_MODELS = ['gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts'] as const;
const TTS_MODEL = TTS_MODELS[0];
const ttsCooldownUntil = new Map<string, number>();

const ALLOWED_VOICES = new Set(['Puck', 'Charon', 'Kore', 'Fenrir', 'Zephyr']);

type AddressKnowledgeMode = 'exact' | 'approx_then_exact' | 'approx_only';

function getApiKey(): string | null {
  const raw = process.env.GEMINI_API_KEY?.trim() ?? '';
  if (!raw || raw === 'MY_GEMINI_API_KEY') return null;
  return raw;
}

function pickVoiceServer(firstName: string, gender?: string): string {
  const f = firstName.toLowerCase().trim();
  const looksFemale =
    gender === 'F' ||
    (!gender &&
      /(?:e|a|ie|ine|elle|ette|ise|ose|use|ane|ène|é)$/.test(f) &&
      ![
        'pierre',
        'guillaume',
        'alexandre',
        'maxime',
        'baptiste',
        'antoine',
        'stéphane',
        'jérôme',
        'philippe',
      ].includes(f));
  if (looksFemale) {
    return (f.charCodeAt(0) || 0) % 2 === 0 ? 'Kore' : 'Zephyr';
  }
  const maleVoices = ['Puck', 'Charon', 'Fenrir'];
  return maleVoices[(f.charCodeAt(0) || 0) % maleVoices.length];
}

function rollAddressKnowledge(poiCategory: string): AddressKnowledgeMode {
  const r = Math.random();
  // Forests, mountains, lakes, highways, construction sites often lack an exact street number
  if (['foret', 'montagne_ski', 'lac_riviere', 'autoroute', 'chantier'].includes(poiCategory)) {
    if (r < 0.22) return 'exact';
    if (r < 0.50) return 'approx_then_exact';
    return 'approx_only';
  }
  // Exact named buildings: still genuinely random!
  if (r < 0.52) return 'exact';
  if (r < 0.78) return 'approx_then_exact';
  return 'approx_only';
}

let cachedAi: GoogleGenAI | null = null;
let cachedAudioAi: GoogleGenAI | null = null;
let cachedKey: string | null = null;

function ensureClients(): {ai: GoogleGenAI; audioAi: GoogleGenAI} | null {
  const apiKey = getApiKey();
  if (!apiKey) return null;
  if (cachedAi && cachedAudioAi && cachedKey === apiKey) {
    return {ai: cachedAi, audioAi: cachedAudioAi};
  }
  cachedKey = apiKey;
  cachedAi = new GoogleGenAI({
    apiKey,
    httpOptions: {headers: {'User-Agent': 'aistudio-build'}},
  });
  // TTS requires v1beta (SDK 3.0+ defaults to v1)
  cachedAudioAi = new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {headers: {'User-Agent': 'aistudio-build'}},
  });
  return {ai: cachedAi, audioAi: cachedAudioAi};
}

function cleanString(value: unknown, maxLen = 500): string {
  if (typeof value !== 'string') return '';
  return value.trim().slice(0, maxLen);
}

function extractJsonObject(text: string): Record<string, unknown> {
  const trimmed = text.trim();
  const fenced = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  const candidate = fenced ? fenced[1].trim() : trimmed;
  return JSON.parse(candidate) as Record<string, unknown>;
}

/**
 * Synthesize speech using ONE exact locked Gemini model+voice if provided,
 * otherwise try TTS_MODELS in order while respecting 429 cooldowns.
 * Never switches to a different voice mid-call!
 */
async function synthesizeFrenchSpeech(
  audioAi: GoogleGenAI,
  text: string,
  voice: string,
  style: string,
  lockedModel?: string
): Promise<{audioBase64: string; mimeType: string; voice: string; model: string} | null> {
  const cleanText = cleanString(text, 420);
  if (!cleanText) return null;
  const safeVoice = ALLOWED_VOICES.has(voice) ? voice : 'Kore';
  const safeStyle =
    cleanString(style, 140) || 'Natural French phone caller, slightly stressed, brisk realistic pace';

  const candidates = lockedModel ? [lockedModel] : [...TTS_MODELS];
  const now = Date.now();

  for (const model of candidates) {
    const blockedUntil = ttsCooldownUntil.get(model) ?? 0;
    if (blockedUntil > now) continue;

    try {
      const interaction = await audioAi.interactions.create(
        {
          model,
          store: false,
          input: [
            {
              type: 'text',
              text: cleanText,
              annotations: [{type: 'speech_metadata', style: safeStyle}],
            },
          ],
          response_format: {type: 'audio'},
          generation_config: {
            speech_config: [{language: 'fr-FR', voice: safeVoice}],
          },
        },
        {timeout: 5500, maxRetries: 0}
      );

      const audio = interaction.output_audio;
      if (audio?.data) {
        return {
          audioBase64: audio.data,
          mimeType: audio.mime_type || 'audio/wav',
          voice: safeVoice,
          model,
        };
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes('429') || /rate limit|quota/i.test(msg)) {
        ttsCooldownUntil.set(model, Date.now() + 30 * 60 * 1000);
        console.warn(`[tts] ${model} rate-limited (429), cooling down for 30 min`);
      } else {
        ttsCooldownUntil.set(model, Date.now() + 2 * 60 * 1000);
        console.warn(`[tts] ${model} error:`, msg.slice(0, 140));
      }
    }
  }
  return null;
}

const GENERATE_CALL_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    title: {
      type: 'string',
      description: 'Titre court sans dévoiler l’adresse exacte',
    },
    callerLabel: {
      type: 'string',
      description: 'Rôle court du requérant (ex: Témoin, Passante, Employé, Étudiant, Randonneur)',
    },
    callerFirstName: {type: 'string'},
    callerLastName: {type: 'string'},
    callerGender: {type: 'string', enum: ['F', 'M']},
    callerPhone: {type: 'string', description: '06 XX XX XX XX ou 07 XX XX XX XX'},
    openingLine: {
      type: 'string',
      description:
        '1 phrase courte et naturelle au téléphone (urgence pompier 18). NE DONNE PAS le nom, NI le téléphone, NI l’adresse exacte, NI le nom précis du bâtiment, NI la commune.',
    },
    ambience: {type: 'string'},
    motif: {type: 'string'},
    victimCount: {type: 'integer'},
    category: {
      type: 'string',
      enum: ['Secours à personne', 'Incendie', 'Accident de la voie publique', 'Opération diverse'],
    },
    priority: {type: 'string', enum: ['P1', 'P2', 'P3']},
    accessNotes: {type: 'string'},
    situationSummary: {
      type: 'string',
      description: 'Fiche canonique immuable : description précise de ce qui se passe exactement sur place (2 phrases).',
    },
    victimDetails: {
      type: 'string',
      description: 'Fiche canonique immuable : âge, sexe, conscience, respiration, blessures ou absence de victime.',
    },
    environmentAndRisks: {
      type: 'string',
      description: 'Fiche canonique immuable : risques, fumée, feu, gaz, trafic, accès, météo locale.',
    },
    hiddenFacts: {
      type: 'string',
      description: 'Faits supplémentaires cohérents avec le bâtiment exact à révéler si demandés.',
    },
    callerPersona: {type: 'string', description: 'Ton/émotion du requérant en quelques mots.'},
    recommendedVehicles: {
      type: 'array',
      items: {type: 'string', enum: ['VSAV', 'FPT', 'VSR', 'EPA', 'VTU', 'VLHR', 'VLI']},
    },
    radioBilan: {type: 'string'},
    radioRenfort: {type: 'string'},
    summaryKeywords: {type: 'array', items: {type: 'string'}},
  },
  required: [
    'title',
    'callerLabel',
    'callerFirstName',
    'callerLastName',
    'callerGender',
    'callerPhone',
    'openingLine',
    'ambience',
    'motif',
    'victimCount',
    'category',
    'priority',
    'accessNotes',
    'situationSummary',
    'victimDetails',
    'environmentAndRisks',
    'hiddenFacts',
    'callerPersona',
    'recommendedVehicles',
    'radioBilan',
    'radioRenfort',
    'summaryKeywords',
  ],
};

const CALLER_REPLY_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  properties: {
    callerReply: {
      type: 'string',
      description: 'Réponse orale très courte (1 phrase naturelle, max 24 mots) en français, 100% cohérente avec la fiche canonique.',
    },
    ficheUpdates: {
      type: 'object',
      additionalProperties: false,
      properties: {
        callerLastName: {type: 'string'},
        callerFirstName: {type: 'string'},
        callerPhone: {type: 'string'},
        commune: {type: 'string'},
        address: {type: 'string'},
        accessNotes: {type: 'string'},
        category: {
          type: 'string',
          enum: ['', 'Secours à personne', 'Incendie', 'Accident de la voie publique', 'Opération diverse'],
        },
        motif: {type: 'string'},
        priority: {type: 'string', enum: ['', 'P1', 'P2', 'P3']},
        victimCount: {type: 'string'},
        summaryAppend: {type: 'string'},
      },
      required: [
        'callerLastName',
        'callerFirstName',
        'callerPhone',
        'commune',
        'address',
        'accessNotes',
        'category',
        'motif',
        'priority',
        'victimCount',
        'summaryAppend',
      ],
    },
    locationUpdate: {
      type: 'object',
      additionalProperties: false,
      properties: {
        precision: {
          type: 'string',
          enum: ['unchanged', 'approximate', 'exact'],
        },
        radiusM: {type: 'integer'},
      },
      required: ['precision', 'radiusM'],
    },
    memoryAppend: {
      type: 'array',
      items: {type: 'string'},
      description: 'Nouveaux faits précis que tu viens d’affirmer/préciser à consigner dans ta fiche mémoire (0 à 2 phrases courtes).',
    },
    revealedKeysDelta: {
      type: 'array',
      items: {type: 'string'},
      description: 'Clés nouvellement révélées parmi: identity, phone, areaHint, exactAddress, access, victims, motif, risks.',
    },
  },
  required: ['callerReply', 'ficheUpdates', 'locationUpdate', 'memoryAppend', 'revealedKeysDelta'],
};

async function startServer() {
  const app = express();
  app.use(express.json({limit: '256kb'}));

  app.get('/api/ai/status', (_req: Request, res: Response) => {
    res.json({configured: Boolean(getApiKey()), model: TEXT_MODEL, ttsModel: TTS_MODEL});
  });

  app.post('/api/ai/generate-call', async (req: Request, res: Response) => {
    const clients = ensureClients();
    if (!clients) {
      res.status(503).json({
        error: 'Clé GEMINI_API_KEY manquante côté serveur. Configurez-la dans Settings > Secrets.',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const poi = (body.poi ?? {}) as Record<string, unknown>;
    const poiName = cleanString(poi.name, 160);
    const poiCategory = cleanString(poi.category, 60);
    const commune = cleanString(poi.commune, 100);
    const address = cleanString(poi.address, 200);
    const areaHint = cleanString(poi.areaHint, 200);
    const themes = Array.isArray(poi.themes)
      ? poi.themes.filter((t): t is string => typeof t === 'string').slice(0, 6)
      : [];
    const weatherLabel = cleanString(body.weatherLabel, 80) || 'Variable';
    const weatherTemp = Number.isFinite(body.weatherTemp) ? Number(body.weatherTemp) : 15;
    const weatherWind = Number.isFinite(body.weatherWind) ? Number(body.weatherWind) : 10;
    const hour = Number.isFinite(body.hour) ? Number(body.hour) : 14;
    const dayType = cleanString(body.dayType, 40) || 'Semaine';
    const includeAudio = Boolean(body.includeAudio);

    if (!poiName || !commune || !address) {
      res.status(400).json({error: 'Paramètres POI incomplets.'});
      return;
    }

    // Decide caller's address knowledge mode randomly BEFORE calling the AI
    const addressKnowledge = rollAddressKnowledge(poiCategory);

    try {
      const prompt = [
        `Prépare la FICHE CANONIQUE D’INTERVENTION avant le décroché (ligne 18, SDIS 38, Isère).`,
        `Lieu EXACT (NE CHANGE JAMAIS CETTE ADRESSE NI CE NOM) : ${poiName} (${poiCategory}), ${address}, ${commune}.`,
        `Indice vague (si demandé) : ${areaHint || commune}.`,
        `Connaissance d’adresse du requérant : ${addressKnowledge === 'exact' ? 'CONNAÎT l’adresse exacte immédiatement' : addressKnowledge === 'approx_then_exact' ? 'Connaît d’abord la zone vague puis retrouve l’adresse exacte si redemandé' : 'NE CONNAÎT QUE LA ZONE APPROXIMATIVE (n’a aucun numéro de rue ni adresse exacte)'}.`,
        `Thèmes réalistes : ${themes.join(', ') || 'intervention pompier'}.`,
        `Contexte : ${dayType}, ${hour}h, météo ${weatherLabel} ${weatherTemp}°C vent ${weatherWind} km/h.`,
        `Règles strictes :`,
        `- L’intervention doit correspondre EXACTEMENT à "${poiName}" et "${address}". Ne JAMAIS inventer une autre rue ou un autre numéro.`,
        `- Remplis situationSummary, victimDetails et environmentAndRisks avec des faits clairs et définitifs.`,
        `- openingLine = 1 phrase d’urgence réaliste et courte SANS donner l’adresse, ni le nom du bâtiment exact, ni la commune, ni le nom, ni le téléphone.`,
        `- Pas de festival géant. Jamais de SMUR/SAMU.`,
      ].join('\n');

      const interaction = await clients.ai.interactions.create({
        model: TEXT_MODEL,
        store: false,
        system_instruction: 'Générateur de fiche canonique CTA-CODIS 38 (français, JSON strict).',
        input: prompt,
        generation_config: {thinking_level: 'minimal'},
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: GENERATE_CALL_SCHEMA,
        },
      });

      const rawText = interaction.output_text;
      if (!rawText) {
        res.status(502).json({error: 'Réponse vide du modèle IA.'});
        return;
      }

      const data = extractJsonObject(rawText);
      const lockedVoiceName = pickVoiceServer(
        String(data.callerFirstName ?? ''),
        String(data.callerGender ?? '')
      );

      let openingAudio: {audioBase64: string; mimeType: string; voice: string; model: string} | null = null;
      if (includeAudio && typeof data.openingLine === 'string' && data.openingLine.trim()) {
        const style = data.callerPersona
          ? `Natural French emergency caller on phone (${String(data.callerPersona)})`
          : 'Natural French emergency caller on phone, slightly stressed';
        openingAudio = await synthesizeFrenchSpeech(
          clients.audioAi,
          data.openingLine,
          lockedVoiceName,
          style
        );
      }

      const lockedVoice = openingAudio
        ? {engine: 'gemini' as const, voiceName: openingAudio.voice, model: openingAudio.model}
        : {engine: 'browser' as const, voiceName: lockedVoiceName};

      const canonSheet = {
        canonId: `canon-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        poiName,
        exactAddress: address,
        commune,
        areaHint: areaHint || `secteur de ${commune}`,
        accessNotes: cleanString(data.accessNotes, 200),
        addressKnowledge,
        callerFirstName: cleanString(data.callerFirstName, 60) || 'Camille',
        callerLastName: cleanString(data.callerLastName, 60) || 'Bernard',
        callerGender: (data.callerGender === 'F' ? 'F' : 'M') as 'F' | 'M',
        callerPhone: cleanString(data.callerPhone, 30) || '06 45 12 88 34',
        callerLabel: cleanString(data.callerLabel, 60) || 'Témoin',
        callerPersona: cleanString(data.callerPersona, 120) || 'Stressé mais coopératif',
        situationSummary: cleanString(data.situationSummary, 350),
        victimDetails: cleanString(data.victimDetails, 260),
        environmentAndRisks: cleanString(data.environmentAndRisks, 260),
        establishedFacts: [] as string[],
        revealedKeys: [] as string[],
      };

      res.json({
        scenario: {
          ...data,
          callerWillKnowExactAddress: addressKnowledge !== 'approx_only',
        },
        addressKnowledge,
        lockedVoice,
        canonSheet,
        ...(openingAudio
          ? {
              audioBase64: openingAudio.audioBase64,
              mimeType: openingAudio.mimeType,
              voice: openingAudio.voice,
              voiceModel: openingAudio.model,
            }
          : {}),
      });
    } catch (err) {
      console.error('[api/ai/generate-call] error:', err);
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Erreur lors de la génération IA.',
      });
    }
  });

  app.post('/api/ai/caller-reply', async (req: Request, res: Response) => {
    const clients = ensureClients();
    if (!clients) {
      res.status(503).json({
        error: 'Clé GEMINI_API_KEY manquante côté serveur. Configurez-la dans Settings > Secrets.',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const operatorMessage = cleanString(body.operatorMessage, 500);
    const scenario = (body.scenario ?? {}) as Record<string, unknown>;
    const canon = (body.canonSheet ?? {}) as Record<string, unknown>;
    const currentFiche = (body.currentFiche ?? {}) as Record<string, unknown>;
    const history = Array.isArray(body.history) ? body.history.slice(-12) : [];
    const includeAudio = body.includeAudio !== false;
    const lockedVoice = (body.lockedVoice ?? null) as
      | {engine?: string; voiceName?: string; model?: string}
      | null;

    const currentPrecision =
      body.locationPrecision === 'exact'
        ? 'exact'
        : body.locationPrecision === 'approximate'
        ? 'approximate'
        : 'unknown';

    const addressKnowledge: AddressKnowledgeMode =
      canon.addressKnowledge === 'exact' ||
      canon.addressKnowledge === 'approx_then_exact' ||
      canon.addressKnowledge === 'approx_only'
        ? canon.addressKnowledge
        : scenario.addressKnowledge === 'exact' ||
          scenario.addressKnowledge === 'approx_then_exact' ||
          scenario.addressKnowledge === 'approx_only'
        ? scenario.addressKnowledge
        : scenario.callerWillKnowExactAddress
        ? 'exact'
        : 'approx_only';

    if (!operatorMessage) {
      res.status(400).json({error: 'Message opérateur vide.'});
      return;
    }

    const canonicalPoiName = cleanString(canon.poiName || scenario.poiName, 160);
    const canonicalAddress = cleanString(canon.exactAddress || scenario.address, 200);
    const canonicalCommune = cleanString(canon.commune || scenario.commune, 100);
    const canonicalAreaHint =
      cleanString(canon.areaHint || scenario.areaHint, 200) || `secteur de ${canonicalCommune}`;
    const canonicalAccess = cleanString(canon.accessNotes || scenario.accessNotes, 200);
    const establishedFacts = Array.isArray(canon.establishedFacts)
      ? canon.establishedFacts.filter((f): f is string => typeof f === 'string').slice(-20)
      : [];
    const revealedKeys = Array.isArray(canon.revealedKeys)
      ? canon.revealedKeys.filter((k): k is string => typeof k === 'string')
      : [];

    try {
      const formattedHistory = history
        .map((m) => {
          const item = (m ?? {}) as Record<string, unknown>;
          return `${item.sender === 'operator' ? 'OP' : 'REQ'}: ${cleanString(item.text, 250)}`;
        })
        .join('\n');

      const locationRule =
        addressKnowledge === 'exact'
          ? `Mode d’adresse : EXACT. Dès que l’opérateur demande le lieu/adresse/commune, donne STRICTEMENT le nom exact "${canonicalPoiName}", l’adresse exacte "${canonicalAddress}" et la commune "${canonicalCommune}" + locationUpdate.precision="exact". Ne modifie et n’invente AUCUN numéro ni nom de rue !`
          : addressKnowledge === 'approx_then_exact'
          ? `Mode d’adresse : APPROX PUIS EXACT. Tant que précision carte="unknown", si OP demande où ça se passe, donne SEULEMENT l’indice vague "${canonicalAreaHint}" + precision="approximate" + radiusM (500-1000). Si précision carte="approximate" et que OP redemande un repère/numéro/adresse précise, donne STRICTEMENT "${canonicalPoiName}", "${canonicalAddress}", "${canonicalCommune}" + precision="exact".`
          : `Mode d’adresse : APPROXIMATIVE UNIQUEMENT. Tu NE CONNAIS PAS l’adresse exacte ni aucun numéro de rue ! Même si l’opérateur redemande plusieurs fois l’adresse précise, dis honnêtement que tu ne vois pas le numéro/la rue et redonne uniquement ta zone approximative "${canonicalAreaHint}" (et un repère naturel). Utilise locationUpdate.precision="approximate" (radiusM 600-1200) dès qu’il demande où tu es, puis "unchanged". NE METS JAMAIS precision="exact".`;

      const prompt = [
        `Tu es le REQUÉRANT au téléphone (18 pompiers Isère). Tu DOIS respecter TA FICHE CANONIQUE mot pour mot sans jamais te contredire.`,
        `=== FICHE CANONIQUE DE L’INTERVENTION ===`,
        `Identité (UNIQUEMENT si demandée) : ${cleanString(canon.callerFirstName || scenario.callerFirstName, 50)} ${cleanString(canon.callerLastName || scenario.callerLastName, 50)}, tél ${cleanString(canon.callerPhone || scenario.callerPhone, 30)}, rôle: ${cleanString(canon.callerLabel || scenario.callerLabel, 60)}.`,
        `Ton : ${cleanString(canon.callerPersona || scenario.callerPersona, 120)}.`,
        `Lieu EXACT (pour référence interne) : ${canonicalPoiName} — ${canonicalAddress} (${canonicalCommune}).`,
        `Indice vague : ${canonicalAreaHint}.`,
        `Accès : ${canonicalAccess || 'aucun'}.`,
        `Situation : ${cleanString(canon.situationSummary || scenario.motif, 350)}.`,
        `Victime(s) : ${cleanString(canon.victimDetails || `${Number(scenario.victimCount ?? 0)} victime(s)`, 260)}.`,
        `Environnement / risques : ${cleanString(canon.environmentAndRisks || scenario.hiddenFacts, 260)}.`,
        `Faits déjà établis pendant l’appel (NE JAMAIS contredire) : ${establishedFacts.length > 0 ? establishedFacts.join(' | ') : 'aucun encore'}.`,
        `Clés déjà révélées : ${revealedKeys.join(', ') || 'aucune'}.`,
        `=== FIN FICHE ===`,
        `Précision carte actuelle : ${currentPrecision}.`,
        locationRule,
        `Fiche opérateur actuelle : ${JSON.stringify(currentFiche)}`,
        `Historique:\n${formattedHistory}`,
        `OP: "${operatorMessage}"`,
        `Règles impératives :`,
        `- Réponse orale TRÈS courte (1 phrase naturelle, max 24 mots en français).`,
        `- NE JAMAIS inventer une autre rue, un autre numéro de rue, ou une autre commune que "${canonicalAddress}, ${canonicalCommune}".`,
        `- NE JAMAIS contredire un fait de la fiche canonique ou de la liste "Faits déjà établis".`,
        `- Ne donne nom, téléphone, adresse ou commune QUE si l’opérateur les a demandés.`,
        `- Tant que précision="unknown" et que OP ne demande PAS le lieu, garde locationUpdate.precision="unchanged".`,
        `- memoryAppend : ajoute 0 à 2 faits courts que tu viens de préciser/révéler pour enrichir ta fiche mémoire.`,
        `- ficheUpdates : remplis UNIQUEMENT ce que tu viens de révéler dans ta réponse, sinon "".`,
      ].join('\n');

      const interaction = await clients.ai.interactions.create({
        model: TEXT_MODEL,
        store: false,
        system_instruction: 'Requérant cohérent au 18 (SDIS 38). Français oral naturel, ultra-concis, JSON strict.',
        input: prompt,
        generation_config: {thinking_level: 'minimal'},
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: CALLER_REPLY_SCHEMA,
        },
      });

      const rawText = interaction.output_text;
      if (!rawText) {
        res.status(502).json({error: 'Réponse vide du modèle IA.'});
        return;
      }

      const data = extractJsonObject(rawText) as {
        callerReply?: string;
        ficheUpdates?: Record<string, string>;
        locationUpdate?: {precision?: string; radiusM?: number};
        memoryAppend?: string[];
        revealedKeysDelta?: string[];
      };

      // Hard-enforce addressKnowledge & canonical address consistency so map pin and text NEVER disagree!
      const rawLoc = data.locationUpdate ?? {precision: 'unchanged', radiusM: 0};
      let nextPrecision: 'unchanged' | 'approximate' | 'exact' =
        rawLoc.precision === 'exact' || rawLoc.precision === 'approximate'
          ? rawLoc.precision
          : 'unchanged';

      if (addressKnowledge === 'approx_only' && nextPrecision === 'exact') {
        nextPrecision = currentPrecision === 'unknown' ? 'approximate' : 'unchanged';
      }

      const ficheUpdates = {...(data.ficheUpdates ?? {})};
      if (nextPrecision === 'exact') {
        // Guarantee fiche address/commune match the exact map pin verbatim!
        ficheUpdates.address = canonicalAddress;
        ficheUpdates.commune = canonicalCommune;
      } else if (addressKnowledge === 'approx_only' && currentPrecision !== 'exact') {
        // Never leak exact street address into fiche for an approx_only caller
        if (ficheUpdates.address && ficheUpdates.address.trim() === canonicalAddress) {
          ficheUpdates.address = canonicalAreaHint;
        }
      }

      // Voice lock: ONLY synthesize via Gemini if this call is locked to 'gemini' AND use its exact model+voice!
      let audioResult: {audioBase64: string; mimeType: string; voice: string; model: string} | null = null;
      let voiceFallbackToBrowser = false;
      if (includeAudio && typeof data.callerReply === 'string' && data.callerReply.trim()) {
        if (lockedVoice?.engine === 'browser') {
          // Stay on the exact same browser voice all call — zero delay, zero voice switch!
          audioResult = null;
        } else {
          const targetVoice =
            lockedVoice?.voiceName && ALLOWED_VOICES.has(lockedVoice.voiceName)
              ? lockedVoice.voiceName
              : pickVoiceServer(
                  cleanString(canon.callerFirstName || scenario.callerFirstName, 50),
                  cleanString(canon.callerGender || scenario.callerGender, 4)
                );
          const persona = cleanString(canon.callerPersona || scenario.callerPersona, 100);
          const style = persona
            ? `Natural French phone caller (${persona}), brisk realistic pace`
            : 'Natural French phone caller, slightly stressed, brisk realistic pace';
          audioResult = await synthesizeFrenchSpeech(
            clients.audioAi,
            data.callerReply,
            targetVoice,
            style,
            lockedVoice?.model
          );
          if (!audioResult && lockedVoice?.engine === 'gemini') {
            voiceFallbackToBrowser = true;
          }
        }
      }

      res.json({
        ...data,
        ficheUpdates,
        locationUpdate: {
          precision: nextPrecision,
          radiusM:
            nextPrecision === 'approximate'
              ? Math.max(500, Math.min(1300, Number(rawLoc.radiusM) || 750))
              : nextPrecision === 'exact'
              ? 10
              : 0,
        },
        voiceFallbackToBrowser,
        ...(audioResult
          ? {
              audioBase64: audioResult.audioBase64,
              mimeType: audioResult.mimeType,
              voice: audioResult.voice,
              voiceModel: audioResult.model,
            }
          : {}),
      });
    } catch (err) {
      console.error('[api/ai/caller-reply] error:', err);
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Erreur lors de la réponse IA.',
      });
    }
  });

  app.post('/api/ai/tts', async (req: Request, res: Response) => {
    const clients = ensureClients();
    if (!clients) {
      res.status(503).json({
        error: 'Clé GEMINI_API_KEY manquante côté serveur. Configurez-la dans Settings > Secrets.',
      });
      return;
    }

    const body = (req.body ?? {}) as Record<string, unknown>;
    const text = cleanString(body.text, 500);
    const requestedVoice = cleanString(body.voice, 24);
    const voice = ALLOWED_VOICES.has(requestedVoice) ? requestedVoice : 'Kore';
    const style =
      cleanString(body.style, 140) ||
      'Natural French phone caller, slightly stressed, brisk realistic pace';
    const lockedModel = cleanString(body.model, 60) || undefined;

    if (!text) {
      res.status(400).json({error: 'Texte TTS vide.'});
      return;
    }

    try {
      const result = await synthesizeFrenchSpeech(clients.audioAi, text, voice, style, lockedModel);
      if (!result) {
        res.status(502).json({error: 'Audio TTS indisponible.'});
        return;
      }
      res.json(result);
    } catch (err) {
      console.error('[api/ai/tts] error:', err);
      res.status(502).json({
        error: err instanceof Error ? err.message : 'Erreur lors de la synthèse vocale.',
      });
    }
  });

  // Mount Vite middlewares in development, static dist/ in production
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get(/.*/, (_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, HOST, () => {
    console.log(`codis18.fr server listening on http://${HOST}:${PORT}`);
  });
}

void startServer();
