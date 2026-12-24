<p align="center">
  <img src="assets/icons/aera_icon.png" alt="Aera Messenger" width="110"/>
</p>

<h1 align="center">Aera Messenger</h1>

<p align="center">
  <b>Across Space &amp; Time</b>
</p>

<p align="center">
  A lightweight, cross-platform messaging app built with Flutter — featuring real-time 1-to-1 &amp; group chats, WebRTC voice calling, simultaneous Live Type &amp; Draw, semantic vector search, custom wallpapers, offline-first caching, and the integrated <b>Aurex AI</b> assistant.
</p>

<p align="center">
  <a href="https://github.com/OnkarGaikwad-astro/Aera">GitHub</a>
  &nbsp;•&nbsp;
  <a href="#screenshots">Screenshots</a>
  &nbsp;•&nbsp;
  <a href="#features">Features</a>
  &nbsp;•&nbsp;
  <a href="#architecture">Architecture</a>
  &nbsp;•&nbsp;
  <a href="#project-structure">Structure</a>
  &nbsp;•&nbsp;
  <a href="#setup">Setup</a>
</p>

---

## Screenshots

> Captured directly from an Android device via `adb`.

<p align="center">
  <img src="assets/screenshots/home_latest.png" alt="Aera Home Screen" width="210"/>
  &nbsp;&nbsp;
  <img src="assets/screenshots/chat_latest.png" alt="Aera Chat with Planet Wallpaper & @Aurex" width="210"/>
  &nbsp;&nbsp;
  <img src="assets/screenshots/aurex_latest.png" alt="Aurex AI Assistant" width="210"/>
</p>

<p align="center">
  <sub><b>Home</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>1-to-1 Chat &amp; @Aurex</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Aurex AI Assistant</b></sub>
</p>

<br/>

<p align="center">
  <img src="assets/screenshots/live_type_latest.png" alt="Live Type Real-Time Typing Pad" width="210"/>
  &nbsp;&nbsp;
  <img src="assets/screenshots/live_draw_latest.png" alt="Live Draw Shared Canvas" width="210"/>
  &nbsp;&nbsp;
  <img src="assets/screenshots/settings_latest.png" alt="Aera Settings" width="210"/>
</p>

<p align="center">
  <sub><b>Live Type</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Live Draw Canvas</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>Settings &amp; Wallpapers</b></sub>
</p>

---

## Features

### Real-Time Messaging & Groups
- **1-to-1 & Group Chats** backed by Supabase PostgreSQL & Realtime
- **Rich Message Types:** text, quoted replies, images with captions, clickable link previews, and `@Aurex` mentions
- **Mass Selection & Delete:** select multiple messages at once with offline-safe pending delete tracking
- **Presence & Receipts:** online status, typing indicators, read receipts, pinned/muted chats
- **Audio Feedback:** preloaded low-latency send/receive pop sounds with automatic mute during active calls

### WebRTC Voice Calling
- **1-to-1 & Group Voice Calls** powered by `flutter_webrtc` + Metered TURN relay (`global.relay.metered.ca`) for NAT/CGNAT traversal
- **Full Call Controls:** Mute, Speakerphone (mobile), Hold/Resume, Minimize to floating banner, and active call banner on Home
- **Decline with Quick Message:** compact **Message** pill on the incoming call screen + inline reply action directly on Android notifications
- **Background Call Support:** high-priority full-screen incoming call notifications (`incoming_calls_channel`), looping ringtone & vibration, headless REST broadcast decline (`POST /realtime/v1/api/broadcast`) + FCM `call_cancel` sync
- **Configurable Quality & Timeouts:** choose Low Data (16 kHz), Balanced, or HD Voice (48 kHz), default speakerphone, and ring timeout (`30s / 45s / 60s`)

### Live Type & Draw (Zero DB Overhead)
- **Dedicated Real-Time Page** (`LiveTypePage`) running entirely over Supabase Realtime Broadcast (`live_type:$chatId`) — no extra Postgres table required
- **Live Type Mode:** see every single letter update live with blinking cursor, `typing live…` indicator, late-joiner sync, copy & clear
- **Live Draw Mode:** normalized `0.0–1.0` shared canvas with smooth quadratic-Bezier strokes, 6 color swatches, 3 brush sizes, true `BlendMode.clear` eraser over translucent wallpapers, undo & clear
- **One-Tap Send to Chat:** post live text or export the drawing canvas as a 2× PNG directly into the chat
- **Push Invite:** sends a one-time notification to the peer/group when you start typing or drawing while they aren't on the screen
- **Animated Astronaut Badge** (`assets/lotties/Astronaut.json`) matching Aera's space theme

### Aurex AI & Semantic Vector Search
- **Server-Side AI Pipeline:** prompts, reply context, and images go to a FastAPI backend (`/aurex` on Vercel) which queries Gemini and writes replies directly to Supabase
- **Conversation Memory:** configurable context window (`4 / 8 / 14` messages) and pgvector similarity retrieval
- **Image Understanding:** analyze attached or replied-to photos in any chat or the dedicated Aurex chatbot page
- **Semantic Search:** search chat history by *meaning* instead of exact keywords via `/search` and pgvector embeddings (`gemini-embedding-001` / Cloudflare Workers AI)

### Custom Wallpapers & Themes
- **Per-Chat, Default Chat, Home & Live Type/Draw Backgrounds** stored locally in Hive
- **Built-in Presets:** Default, Planet (`assets/images/planet.jpg`), Cosmos, Teal, Aurora, Noir, and Dusk
- **Custom Images:** pick any image from your device gallery (works on both Android & Web) with an automatic legibility scrim and preview thumbnail
- **Dark & Light Themes** with responsive split-pane desktop layout on Web (`width >= 820px`)

### Offline-First Caching & Multi-Device Push
- **Hive Local Storage** for instant startup, cached contacts, messages, media caches, and settings
- **Sync Queue (`SyncQueueService`)** for resilient offline message sending, edits, profile updates, and batch deletes
- **Multi-Device FCM:** per-device token tracking in `user_fcm_tokens` so every signed-in device receives push notifications

### Lightweight Release Build
- Trimmed unused heavy dependencies (`agora_rtc_engine`, `tflite_flutter`, unused Gemini SDKs) and pruned unreferenced assets
- Split-per-ABI Android release APK reduced from ~300 MB down to **~21 MB**

---

## Architecture

```text
                       ┌──────────────────────────┐
                       │  Flutter App (Android /  │
                       │       iOS / Web)         │
                       └────────────┬─────────────┘
                                    │
        ┌───────────────────┬───────┴────────┬───────────────────┐
        ▼                   ▼                ▼                   ▼
┌───────────────┐   ┌───────────────┐ ┌───────────────┐  ┌───────────────┐
│   Supabase    │   │   Firebase    │ │ FastAPI Server│  │     Hive      │
│ Postgres /    │   │ Auth / FCM    │ │   (Vercel)    │  │ Local Cache & │
│ Realtime /    │   │               │ │ /send /aurex  │  │  Sync Queue   │
│ Storage /     │   └───────────────┘ │ /search       │  └───────────────┘
│ pgvector      │                     └───────┬───────┘
└───────────────┘                             │
        ▲                                     ▼
        │                             ┌───────────────┐
        └──── Direct AI writes ───────│  Gemini API   │
                                      └───────────────┘

        WebRTC Voice Calls: Peer ↔ Metered TURN/STUN ↔ Peer
        (Signaling & Live Type/Draw over Supabase Realtime Broadcast)
```

| Service | Responsibility |
|---|---|
| **Flutter & Dart** | Cross-platform UI, state management, WebRTC & canvas rendering |
| **Firebase Auth** | Email/password & Google Sign-In authentication |
| **Firebase Cloud Messaging** | Push notifications, multi-device alerts & background call wakes |
| **Supabase (PostgreSQL + pgvector)** | Chats, contacts, groups, media storage, Realtime Broadcast & vector embeddings |
| **FastAPI on Vercel** | Secure FCM dispatch, Supabase webhook handler, Aurex Gemini proxy & semantic search |
| **Metered TURN / STUN** | Reliable WebRTC voice relay across cellular CGNAT networks |
| **Hive** | Offline cache, settings, custom wallpapers, and retry outbox |

---

## Project Structure

```text
aurex_messenger/
├── android/                        # Android config, manifest permissions & Gradle
├── assets/
│   ├── icons/                      # Launcher & web icons
│   ├── images/                     # ai.png, planet.jpg, branding images
│   ├── lotties/                    # Astronaut.json & loading animations
│   ├── screenshots/                # README screenshots
│   └── sounds/                     # Message send & receive sounds
├── lib/
│   ├── core/
│   │   ├── constants/              # App colors, URLs, channels & Hive keys
│   │   ├── services/
│   │   │   ├── ai_service.dart     # FastAPI /aurex & /search client
│   │   │   ├── app_state.dart      # Reactive state, settings & wallpapers
│   │   │   ├── auth_service.dart   # Firebase Auth + Google Sign-In
│   │   │   ├── call_service.dart   # WebRTC + Supabase Broadcast voice calling
│   │   │   ├── link_preview_service.dart
│   │   │   ├── media_service.dart
│   │   │   ├── notification_service.dart  # FCM, call popups & inline reply
│   │   │   ├── sound_service.dart
│   │   │   ├── supabase_chat_api.dart
│   │   │   └── sync_queue_service.dart    # Offline outbox & context summary
│   │   └── utils/                  # MessageParser & helpers
│   ├── screens/
│   │   ├── auth/                   # Login screen
│   │   ├── chat/                   # ChatPage, GroupChatPage, ChatbotPage, LiveTypePage
│   │   ├── contacts/               # Add contact, contact info, group info
│   │   ├── home/                   # HomePage & drawer
│   │   └── settings/               # Settings & About Developer
│   ├── widgets/
│   │   ├── call/                   # CallOverlay (in-app full-screen & minimized)
│   │   ├── chat/                   # MessageBubble, SemanticSearchSheet, LinkPreviewCard
│   │   └── common/                 # WallpaperBackground, WallpaperPickerSheet
│   ├── firebase_options.dart
│   └── main.dart
├── web/                            # Favicon, icons & PWA manifest
├── pubspec.yaml
└── README.md
```

---

## Setup

### Requirements
- Flutter SDK & Dart SDK (`^3.8.1`)
- Firebase project (Auth + Cloud Messaging)
- Supabase project (PostgreSQL, Storage, Realtime & `pgvector`)
- FastAPI notification/AI server deployed (e.g., on Vercel) with `FIREBASE_SERVICE_ACCOUNT`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and `GEMINI_API_KEYS`

### 1. Clone & Install
```bash
git clone https://github.com/OnkarGaikwad-astro/Aera.git
cd Aera
flutter pub get
```

### 2. Configure Firebase & Supabase
- Android: place `google-services.json` in `android/app/`
- iOS: place `GoogleService-Info.plist` in `ios/Runner/`
- Verify `lib/firebase_options.dart` and `lib/core/constants/app_constants.dart` point to your Firebase project, Supabase project, and notification/AI server URLs.

### 3. Run & Build
```bash
# Run on connected device / emulator
flutter run

# Lightweight split Android release APK (~21 MB)
flutter build apk --release --split-per-abi

# Web release build
flutter build web --release --no-wasm-dry-run
```

---

<p align="center">
  Built with Flutter by <b>Onkar Gaikwad (Astro)</b>
</p>
