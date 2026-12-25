<!-- Animated Cosmic Wave Header -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:070E1E,45:10244D,100:2563EB&height=210&section=header&text=AERA%20MESSENGER&fontSize=46&fontColor=F8FAFC&fontAlignY=38&desc=Across%20Space%20%26%20Time%20%E2%80%A2%20Flutter%20%C2%B7%20Supabase%20%C2%B7%20WebRTC%20%C2%B7%20Aurex%20AI&descSize=16&descAlignY=60&descColor=CBD5E1&animation=fadeIn" alt="Aera Messenger Banner" width="100%" />
</p>

<!-- App Icon + Animated Typing Subtitle -->
<p align="center">
  <img src="assets/icons/aera_icon.png" alt="Aera Messenger Logo" width="104" style="border-radius: 26px;" />
</p>

<p align="center">
  <a href="https://github.com/OnkarGaikwad-astro/Aera">
    <img src="https://readme-typing-svg.demolab.com?font=Space+Grotesk&weight=600&size=20&duration=2800&pause=900&color=60A5FA&center=true&vCenter=true&width=640&lines=Real-Time+1-to-1+%26+Group+Messaging;Orbit+Room+%E2%80%94+Live+Type+%26+Draw+Together;Vault+Mode+E2EE+%E2%80%A2+Self-Destructing+Vanish+Mode;Semantic+Vector+Search+%26+Integrated+Aurex+AI;Native-Grade+WebRTC+Voice+Calling+%26+Offline+Sync" alt="Typing Animation" />
  </a>
</p>

<!-- Badges -->
<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-2563EB?style=for-the-badge&logo=github&logoColor=white" alt="Version" />
  <img src="https://img.shields.io/badge/Flutter-3.x-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter" />
  <img src="https://img.shields.io/badge/Dart-3.8%2B-0175C2?style=for-the-badge&logo=dart&logoColor=white" alt="Dart" />
  <img src="https://img.shields.io/badge/Supabase-Realtime%20%2B%20pgvector-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white" alt="Supabase" />
  <img src="https://img.shields.io/badge/Firebase-Auth%20%2B%20FCM-FFCA28?style=for-the-badge&logo=firebase&logoColor=black" alt="Firebase" />
  <img src="https://img.shields.io/badge/WebRTC-P2P%20Voice-333333?style=for-the-badge&logo=webrtc&logoColor=white" alt="WebRTC" />
  <img src="https://img.shields.io/badge/Gemini-2.5%20Flash-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini" />
  <img src="https://img.shields.io/badge/APK%20Size-~21%20MB-0EA5E9?style=for-the-badge&logo=android&logoColor=white" alt="APK Size" />
</p>

<!-- Quick Navigation -->
<p align="center">
  <a href="#-screenshots"><b>Screenshots</b></a>
  &nbsp;&bull;&nbsp;
  <a href="#-flagship-features"><b>Features</b></a>
  &nbsp;&bull;&nbsp;
  <a href="#-interactions--gestures"><b>Gestures</b></a>
  &nbsp;&bull;&nbsp;
  <a href="#-architecture"><b>Architecture</b></a>
  &nbsp;&bull;&nbsp;
  <a href="#-project-structure"><b>Structure</b></a>
  &nbsp;&bull;&nbsp;
  <a href="#-getting-started"><b>Setup</b></a>
</p>

<br/>

<p align="center">
  <b>Aera</b> is a fast, aesthetic, offline-first cross-platform messenger engineered with Flutter for <b>Android &amp; Web</b>.<br/>
  Built with zero unnecessary bloat, it blends encrypted messaging, ephemeral vanish chats, real-time co-typing &amp; drawing, semantic AI memory, crisp WebRTC voice calling, and custom space-inspired visuals into a ~21 MB split-ABI build.
</p>

<!-- Subtle Animated Divider -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:070E1E,50:3B82F6,100:070E1E&height=2" width="85%" alt="divider"/>
</p>

## 📸 Screenshots

> Captured directly from an Android device via `adb`.

<div align="center">

| **Home & Paper Plane Refresh** | **1-to-1 Chat & `@Aurex`** | **Aurex AI Assistant** |
| :---: | :---: | :---: |
| <img src="assets/screenshots/home_latest.png" alt="Aera Home Screen" width="235"/> | <img src="assets/screenshots/chat_latest.png" alt="Aera Chat with Planet Wallpaper and @Aurex" width="235"/> | <img src="assets/screenshots/aurex_latest.png" alt="Aurex AI Assistant" width="235"/> |
| <sub>Custom wallpapers, meaning search chips & live previews</sub> | <sub>Inline `@Aurex`, link cards, Vault & reactions</sub> | <sub>Dedicated AI chat with summarized memory</sub> |

<br/>

| **Orbit Room — Live Type** | **Orbit Room — Live Draw** | **Settings & Wallpapers** |
| :---: | :---: | :---: |
| <img src="assets/screenshots/live_type_latest.png" alt="Orbit Room Live Type" width="235"/> | <img src="assets/screenshots/live_draw_latest.png" alt="Orbit Room Live Draw" width="235"/> | <img src="assets/screenshots/settings_latest.png" alt="Aera Settings" width="235"/> |
| <sub>Character-by-character typing over Realtime Broadcast</sub> | <sub>Normalized Bezier canvas, eraser & 2× PNG export</sub> | <sub>AI context, call quality, vanish & wallpaper controls</sub> |

</div>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:070E1E,50:3B82F6,100:070E1E&height=2" width="85%" alt="divider"/>
</p>

## ✨ Flagship Features

### 🔒 Vault Mode (End-to-End Encryption)
- Pure-Dart authenticated symmetric encryption (`enc:v1:<iv>:<mac>:<ct>`) built with **SHA-256 CTR + HMAC-SHA256** (`crypto`).
- Per-chat passphrases stored locally in Hive — encrypted payloads are unreadable without the shared key.
- Minimal **monochrome shield indicator** (`Icons.shield_outlined`) right beside the peer/group name in the AppBar when Vault Mode is enabled — tap it to manage or lock instantly.
- Matching clean monochrome icons inside message bubbles and Home chat previews (no loud emojis clashing with your theme).

### ⏱️ Vanish Mode (Offline-Safe Self-Destructing Messages)
- Zero-migration ephemeral envelope (`{"_v":1,"ttl":...,"exp":...,"body":...}`) — no extra database table required.
- **Live 1-second countdown** inside each disappearing bubble powered by a shared `ValueNotifier<int>` tick.
- Survives airplane mode & closed apps: `VanishService.sweepNow()` automatically purges expired messages on launch and resume, keeping failed deletes queued in `pendingDeletes` until online.

### 🚀 Orbit Room — Live Type & Draw
- Dedicated real-time screen (`LiveTypePage`) powered **100% by Supabase Realtime Broadcast** (`live_type:$chatId`) — zero Postgres writes per keystroke.
- **Type Mode:** Watch every single letter appear simultaneously with live typing status, late-joiner sync, copy & clear.
- **Draw Mode:** Smooth normalized `0.0–1.0` quadratic-Bezier canvas with 6 swatches, 3 brush widths, true `BlendMode.clear` eraser over translucent wallpapers, undo & clear.
- **Live Floating Emoji Reactions** (`❤️ 😂 🔥 👏 😮`), integrated **Voice Call** toggle, one-tap **Send to Chat** (text or 2× PNG), and a one-time push invite when your peer isn't in the room.
- Animated **Astronaut** badge (`assets/lotties/Astronaut.json`) matching Aera's orbital aesthetic.

### 💗 Live Reactions & Crisp Timestamps
- Real-time message reactions synced over Supabase Realtime Broadcast (`reactions:$chatId`) with Hive persistence across restarts.
- **Floating Reaction Pill Bar** pops directly above the message on double-tap with smooth `Curves.easeOutBack` spring animation and clamped screen bounds.
- Reaction pills hug the bubble edge with **zero overlap** against tap-to-reveal timestamps — tapping any bubble smoothly slides the timestamp right underneath the reaction pill.

### 🧠 Aurex AI & Semantic Vector Search
- **Inline `@Aurex`** mentions in 1-to-1 and group chats plus a dedicated **Aurex AI Chatbot** screen.
- **Vision & Context Memory:** Analyzes attached or replied-to images and pulls summarized conversation context (`4 / 8 / 14` messages) + pgvector similarity matches.
- **Semantic Search** (accessible from the clean AppBar popup menu & Home search chips): Finds messages by *meaning* using 768-dim **Cloudflare Workers AI (`@cf/baai/bge-base-en-v1.5`)** embeddings in Supabase `pgvector`.
- **Key-Accurate Jump & Highlight:** Uses `GlobalKey` + `Scrollable.ensureVisible` to land squarely on the matched bubble — even past tall photos or link previews — with a smooth `1.2s` highlight pulse.

### 📞 Native-Grade WebRTC Voice Calling
- Low-latency **1-to-1 & Group Voice Calls** powered by `flutter_webrtc` + Metered TURN/STUN (`global.relay.metered.ca`) for reliable NAT/CGNAT traversal.
- Aesthetic Aera-themed **Call Overlay** with blurred avatar backdrop, squircle geometry, Mute, Speakerphone, Hold/Resume, and Minimize to an active-call banner on Home.
- **Quick-Reply Decline:** Compact **Message** pill on the incoming call screen + inline reply & decline actions directly inside Android notifications.
- **Background Calling:** High-priority full-screen incoming call notifications, looping ringtone & vibration, headless REST broadcast decline (`POST /realtime/v1/api/broadcast`), and FCM `call_cancel` sync.
- Configurable audio quality (**Low Data 16 kHz / Balanced / HD Voice 48 kHz**), default speakerphone, and ring timeout (`30s / 45s / 60s`).

### ⏰ Scheduled Messages
- Long-press the **Send** button to schedule any message for later delivery.
- Stored locally in Hive with a live manage banner and rendered inline inside the chat as a native left-aligned scheduled bubble.

### ✈️ Paper Plane Pull-to-Refresh
- Custom-painted **Paper Plane** pull-to-refresh (`SnapchatRefresh`) with:
  - Escalating haptic pulse cadence (`190ms → 65ms`) as you pull to arm
  - Subtle wiggle, tilt & rubber-band resistance
  - Full-screen **Bezier flyover** straight over your contact tiles on release with a 24-segment tapering ribbon contrail and twinkling sparks.

### 🎨 Custom Wallpapers & Clean UI
- Independent **Home**, **Orbit Room**, **Default Chat**, and **Per-Chat** wallpapers — built-in presets (*Default, Planet, Cosmos, Teal, Aurora, Noir, Dusk*) plus any gallery image (`img:<base64>`) with an automatic legibility scrim.
- **Keyboard-Locked Rendering:** Anchored inside `ClipRect` + `Positioned` to `MediaQuery.sizeOf(context).height`, so opening the keyboard never zooms or stretches your wallpaper.
- **Minimal, Uncluttered AppBar:** Only *Live Type & Draw*, *Voice Call*, and `⋮` stay visible; *Semantic Search*, *Vault Mode*, *Vanish Mode*, *Select Messages*, *AI Memory*, and *Clear Chat* live cleanly in the menu; *Chat Wallpaper* and *Remove Contact* live in Contact/Group Info.
- **Responsive Design:** Adapts cleanly across phones and desktop/Web split-pane layouts (`width >= 820px`).

### 📡 Offline-First Sync & Slim Status Strip
- **Hive Local Storage** caches contacts, messages, reactions, settings, wallpapers, and avatars for instant cold starts.
- **SyncQueueService** queues outgoing messages, edits, images, profile updates, and batch deletes when offline, retrying automatically with order preservation.
- **Auto-Hide `NetworkStatusStrip`** appears discreetly at the top of chats only while syncing or offline (`Offline • X queued message(s) — Retry`) and vanishes the moment everything is synced.

<!-- Subtle Animated Divider -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:070E1E,50:3B82F6,100:070E1E&height=2" width="85%" alt="divider"/>
</p>

## 🕹️ Interactions & Gestures

| Gesture / Action | What It Does |
| :--- | :--- |
| **Double-tap any message** | Opens the floating reaction pill bar right above the bubble |
| **Tap a message bubble** | Smoothly reveals/hides the timestamp below the bubble (never overlaps reactions) |
| **Tap a reaction pill** | Toggles your reaction in real time |
| **Swipe right on a message** | Quick reply with haptic feedback |
| **Long-press a message** | Context menu (copy, reply, edit, delete, select) |
| **Long-press Send button** | Opens **Schedule Message** picker |
| **Pull down on Home** | Triggers the custom Paper Plane flyover refresh |
| **Tap username in AppBar** | Opens Contact / Group Info (including **Chat Wallpaper** & **Remove Contact / Exit Group**) |
| **Tap shield icon in AppBar** | Opens **Vault Mode (E2EE)** controls directly |
| **Tap `@Aurex` in chat** | Mentions Aurex AI with context memory & optional image vision |

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:070E1E,50:3B82F6,100:070E1E&height=2" width="85%" alt="divider"/>
</p>

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Flutter App\n(Android & Web)"] -->|"Chats, Storage,\nRealtime Broadcast"| B["Supabase\n(Postgres + pgvector)"]
    A -->|"Auth & Push Wakes"| C["Firebase\n(Auth + FCM v1)"]
    A -->|"Instant Cache,\nVault, Outbox"| D["Hive\nLocal Storage"]
    A -->|"/aurex · /search · /send"| E["FastAPI Backend\n(Vercel)"]
    E -->|"LLM Replies &\nVision"| F["Gemini 2.5 Flash"]
    E -->|"768-dim Free\nEmbeddings"| G["Cloudflare Workers AI\nbge-base-en-v1.5"]
    E -->|"Background\nVector Write"| B
    E -->|"High-Priority\nFCM Dispatch"| C
    A <-->|"WebRTC Audio\n(TURN/STUN)"| H["Metered Relay\n& Peer Device"]
```

<details>
<summary><b>Click to expand Tech Stack Breakdown</b></summary>
<br/>

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Client Framework** | Flutter 3 / Dart `^3.8.1` | Cross-platform Android & Web UI, custom painters, animations |
| **Authentication** | Firebase Auth + Google Sign-In | Email/password & OAuth sign-in |
| **Database & Storage** | Supabase PostgreSQL & Storage | Contacts, groups, messages, media uploads, `pgvector` embeddings |
| **Real-Time Transport** | Supabase Realtime Broadcast | Typing indicators, WebRTC signaling, Orbit Room, live reactions |
| **Voice Calling** | `flutter_webrtc` + Metered TURN | Peer-to-peer & group voice calling with NAT/CGNAT traversal |
| **Push Notifications** | Firebase Cloud Messaging (v1) | Multi-device alerts, background call popups, inline replies |
| **AI & Vision** | Gemini 2.5 Flash (via FastAPI) | `@Aurex` mentions, image understanding, summarized memory |
| **Embeddings** | Cloudflare `bge-base-en-v1.5` | 768-dim semantic search vectors without consuming Gemini quota |
| **Encryption** | `crypto` (SHA-256 CTR + HMAC) | Pure-Dart authenticated E2EE for Vault Mode |
| **Local Persistence** | Hive | Offline cache, outbox queue, settings, wallpapers, scheduled msgs |

</details>

<details>
<summary><b>Click to expand Backend Optimization Notes</b></summary>
<br/>

The companion FastAPI backend on Vercel is optimized for low latency:
- Uses `BackgroundTasks` to dispatch FCM pushes immediately and generate/patch message embeddings asynchronously afterward.
- Caches Firebase OAuth access tokens and Gemini API keys (5-minute TTL) to avoid redundant network round-trips.
- Uses a persistent `requests.Session()` and `ThreadPoolExecutor` for fast multi-device push fan-out.
- Respects Vanish Mode envelopes when formatting push notification previews.

</details>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:070E1E,50:3B82F6,100:070E1E&height=2" width="85%" alt="divider"/>
</p>

## 📂 Project Structure

```text
aurex_messenger/
├── android/                            # Android config, manifest permissions & Gradle
├── assets/
│   ├── icons/                          # Launcher & web icons
│   ├── images/                         # ai.png, planet.jpg, branding images
│   ├── lotties/                        # Astronaut.json & micro-animations
│   ├── screenshots/                    # README screenshots
│   └── sounds/                         # Synced message send & receive sounds
├── lib/
│   ├── core/
│   │   ├── constants/                  # Colors, URLs, channels & Hive box keys
│   │   ├── services/
│   │   │   ├── ai_service.dart         # FastAPI /aurex & /search client
│   │   │   ├── app_state.dart          # Reactive state, settings & wallpapers
│   │   │   ├── auth_service.dart       # Firebase Auth + Google Sign-In
│   │   │   ├── call_service.dart       # WebRTC + Supabase Broadcast calling
│   │   │   ├── link_preview_service.dart
│   │   │   ├── media_service.dart
│   │   │   ├── notification_service.dart # FCM, call popups & inline reply
│   │   │   ├── reaction_service.dart   # Realtime Broadcast + Hive reactions
│   │   │   ├── scheduled_message_service.dart
│   │   │   ├── sound_service.dart
│   │   │   ├── supabase_chat_api.dart
│   │   │   ├── sync_queue_service.dart # Offline outbox + reactive sync notifiers
│   │   │   ├── vanish_service.dart     # 1s tick & offline expiry sweep
│   │   │   └── vault_service.dart      # SHA-256 CTR + HMAC-SHA256 E2EE
│   │   └── utils/                      # MessageParser & helpers
│   ├── screens/
│   │   ├── auth/                       # Login & bio setup
│   │   ├── chat/                       # ChatPage, GroupChatPage, ChatbotPage, LiveTypePage
│   │   ├── contacts/                   # Add contact, create group, contact/group info
│   │   ├── home/                       # HomePage, contact tile & drawer
│   │   └── settings/                   # Settings & About Developer
│   ├── widgets/
│   │   ├── call/                       # CallOverlay (full-screen & minimized)
│   │   ├── chat/                       # MessageBubble, Vault/Vanish/Schedule/Search sheets
│   │   ├── common/                     # WallpaperBackground, Picker, NetworkStatusStrip
│   │   └── snapchat_refresh.dart       # Custom Paper Plane pull-to-refresh
│   ├── firebase_options.dart
│   └── main.dart
├── web/                                # Favicon, icons & PWA manifest
├── pubspec.yaml
└── README.md
```

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:070E1E,50:3B82F6,100:070E1E&height=2" width="85%" alt="divider"/>
</p>

## 🚀 Getting Started

### Prerequisites
- **Flutter SDK** & **Dart SDK** (`^3.8.1`)
- **Firebase project** with Authentication (Email/Password + Google) & Cloud Messaging enabled
- **Supabase project** with PostgreSQL, Storage, Realtime & `pgvector` enabled
- **FastAPI server** (e.g., on Vercel) configured with:
  - `FIREBASE_SERVICE_ACCOUNT`
  - `SUPABASE_URL` & `SUPABASE_SERVICE_ROLE_KEY`
  - `GEMINI_API_KEYS` (or `GEMINI_API_KEY`)
  - `CLOUDFLARE_ACCOUNT_ID` & `CLOUDFLARE_API_TOKEN`

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/OnkarGaikwad-astro/Aera.git
cd Aera
flutter pub get
```

### 2. Configure Firebase & Supabase
- **Android:** place `google-services.json` inside `android/app/`
- **iOS:** place `GoogleService-Info.plist` inside `ios/Runner/`
- Update `lib/firebase_options.dart` and `lib/core/constants/app_constants.dart` with your project URLs.

### 3. Run & Build
```bash
# Run on a connected device or emulator
flutter run

# Lightweight split-per-ABI Android release APK (~21 MB)
flutter build apk --release --split-per-abi

# Web release build
flutter build web --release --no-wasm-dry-run

# Static analysis check
dart analyze lib
```

<!-- Animated Cosmic Wave Footer -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563EB,55:10244D,100:070E1E&height=130&section=footer&text=Built%20with%20%E2%9D%A4%EF%B8%8F%20%26%20Flutter%20by%20Onkar%20Gaikwad%20(Astro)&fontSize=15&fontColor=E2E8F0&fontAlignY=66&animation=twinkling" alt="Aera Footer" width="100%" />
</p>
