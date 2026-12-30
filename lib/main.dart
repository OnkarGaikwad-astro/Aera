import 'dart:async';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/call_service.dart';
import 'package:aera/core/services/notes_service.dart';
import 'package:aera/core/services/notification_service.dart';
import 'package:aera/core/services/pinned_message_service.dart';
import 'package:aera/core/services/scheduled_message_service.dart';
import 'package:aera/core/services/share_intent_service.dart';
import 'package:aera/core/services/snaps_service.dart';
import 'package:aera/core/services/stories_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/services/vanish_service.dart';
import 'package:aera/core/services/reaction_service.dart';
import 'package:aera/core/services/vault_service.dart';
import 'package:aera/firebase_options.dart';
import 'package:aera/screens/auth/login_page.dart';
import 'package:aera/screens/home/home_page.dart';
import 'package:aera/widgets/call/call_overlay.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:hive_flutter/hive_flutter.dart';
import 'package:supabase_flutter/supabase_flutter.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  await Supabase.initialize(
    url: AppConstants.supabaseUrl,
    publishableKey: AppConstants.supabaseAnonKey,
  );

  await Hive.initFlutter();
  await Future.wait([
    Hive.openBox(AppConstants.hiveBoxCache),
    Hive.openBox(AppConstants.hiveBoxMessages),
    Hive.openBox(AppConstants.hiveBoxTheme),
    Hive.openBox(AppConstants.hiveBoxApiKeys),
    Hive.openBox(AppConstants.hiveBoxOutbox),
  ]);

  AppState.instance.loadFromCache();
  VaultService.instance.loadFromCache();
  ReactionService.instance.loadFromCache();
  PinnedMessageService.instance.loadFromCache();
  NotesService.instance.loadFromCache();
  SnapsService.instance.loadFromCache();
  StoriesService.instance.loadFromCache();

  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
  await NotificationService.instance.initialize();

  runApp(const MyApp());
}

class MyApp extends StatefulWidget {
  const MyApp({super.key});

  @override
  State<MyApp> createState() => _MyAppState();
}

class _MyAppState extends State<MyApp> with WidgetsBindingObserver {
  StreamSubscription<RemoteMessage>? _fcmSub;
  StreamSubscription<RemoteMessage>? _fcmOpenedSub;
  StreamSubscription<String>? _fcmTokenSub;
  Timer? _presenceHeartbeat;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initApp();
  }

  Future<void> _initApp() async {
    if (!kIsWeb) {
      await NotificationService.instance.requestPermission();

      final initialMsg = await FirebaseMessaging.instance.getInitialMessage();
      if (initialMsg != null) {
        NotificationService.instance.handleNotificationNavigation(initialMsg);
      }

      _fcmOpenedSub = FirebaseMessaging.onMessageOpenedApp.listen((message) {
        NotificationService.instance.handleNotificationNavigation(message);
      });

      _fcmSub = FirebaseMessaging.onMessage.listen((RemoteMessage message) {
        final eventType = message.data['event']?.toString() ?? '';
        if (eventType == 'incoming_call') {
          CallService.instance.handleIncomingCallFromPush(
            message.data,
            autoAccept: false,
          );
          return;
        }
        if (eventType == 'call_cancel') {
          NotificationService.instance.cancelIncomingCallNotification();
          CallService.instance.handleCallCancelFromPush(message.data);
          return;
        }
        final sendId = message.data['send_id']?.toString();
        if (sendId != null && sendId.isNotEmpty && !sendId.contains('@')) {
          chatApi.syncNewMessages(
            sendId,
            afterTimestamp: AppState.instance.getLastTimestamp(sendId),
          );
        } else {
          _refreshAllChats();
        }
        NotificationService.instance.showForegroundNotification(message);
      });

      _fcmTokenSub = FirebaseMessaging.instance.onTokenRefresh.listen((_) {
        if (AuthService.instance.isLoggedIn) {
          chatApi.saveFcmToken();
        }
      });
    }

    SyncQueueService.instance.startAutoRetry();
    VanishService.instance.startSweepTimer();
    ScheduledMessageService.instance.startTimer();
    if (!kIsWeb) {
      ShareIntentService.instance.initialize();
    }
    _presenceHeartbeat = Timer.periodic(const Duration(seconds: 60), (_) {
      if (AuthService.instance.isLoggedIn) {
        chatApi.setOnline();
      }
    });

    if (AuthService.instance.isLoggedIn) {
      final email = AuthService.instance.currentEmail;
      chatApi.fetchApiKeys();
      chatApi.saveFcmToken();
      chatApi.subscribeGroups();
      chatApi.setOnline();
      CallService.instance.startListeningForIncomingCalls();
      SyncQueueService.instance.flushQueue();
      if (email != null) {
        chatApi.updateLastSeen(email);
        _refreshContacts(email);
        _refreshAllChats();
      }
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (!AuthService.instance.isLoggedIn) return;
    if (state == AppLifecycleState.resumed) {
      VanishService.instance.sweepNow();
      ScheduledMessageService.instance.dispatchDue();
      chatApi.setOnline();
      SyncQueueService.instance.flushQueue();
      _refreshAllChats();
    } else if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.detached) {
      chatApi.setOffline();
      final email = AuthService.instance.currentEmail;
      if (email != null) {
        chatApi.updateLastSeen(email);
      }
    }
  }

  Future<void> _refreshContacts(String email) async {
    try {
      final contacts = await chatApi.getUserContacts(email);
      AppState.instance.updateContacts(contacts);
    } catch (_) {}
  }

  Future<void> _refreshAllChats() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    try {
      final chats = await chatApi.getAllChatsFormatted(email);
      AppState.instance.mergeAllChats(chats);
    } catch (_) {}
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _presenceHeartbeat?.cancel();
    SyncQueueService.instance.stopAutoRetry();
    _fcmSub?.cancel();
    _fcmOpenedSub?.cancel();
    _fcmTokenSub?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    const pageTransitions = PageTransitionsTheme(
      builders: {
        TargetPlatform.android: CupertinoPageTransitionsBuilder(),
        TargetPlatform.iOS: CupertinoPageTransitionsBuilder(),
        TargetPlatform.windows: CupertinoPageTransitionsBuilder(),
        TargetPlatform.macOS: CupertinoPageTransitionsBuilder(),
        TargetPlatform.linux: CupertinoPageTransitionsBuilder(),
      },
    );

    return ValueListenableBuilder<bool>(
      valueListenable: AppState.instance.isDark,
      builder: (_, isDark, _) => ValueListenableBuilder<bool>(
        valueListenable: AppState.instance.amoledMode,
        builder: (_, amoled, _) {
        final useAmoled = isDark && amoled;
        return MaterialApp(
          navigatorKey: navigatorKey,
          debugShowCheckedModeBanner: false,
          themeMode: isDark ? ThemeMode.dark : ThemeMode.light,
          themeAnimationDuration: const Duration(milliseconds: 280),
          themeAnimationCurve: Curves.easeOutCubic,
          theme: ThemeData.light().copyWith(
            scaffoldBackgroundColor: kLightBackground,
            colorScheme: const ColorScheme.light(
              primary: kLightAppBar,
              secondary: Color(0xFFB5935A),
              surface: kLightSurface,
              onSurface: kLightTextPrimary,
            ),
            appBarTheme: const AppBarTheme(
              backgroundColor: kLightAppBar,
              foregroundColor: Color(0xFFFAF6F0),
              elevation: 0,
              scrolledUnderElevation: 0,
              surfaceTintColor: Colors.transparent,
            ),
            dividerColor: kLightDivider,
            floatingActionButtonTheme: const FloatingActionButtonThemeData(
              backgroundColor: kLightAppBar,
              foregroundColor: Color(0xFFFAF6F0),
            ),
            elevatedButtonTheme: ElevatedButtonThemeData(
              style: ElevatedButton.styleFrom(
                backgroundColor: kLightAppBar,
                foregroundColor: const Color(0xFFFAF6F0),
              ),
            ),
            textButtonTheme: TextButtonThemeData(
              style: TextButton.styleFrom(
                foregroundColor: kLightAppBar,
              ),
            ),
            switchTheme: SwitchThemeData(
              thumbColor: WidgetStateProperty.resolveWith(
                (states) => states.contains(WidgetState.selected)
                    ? const Color(0xFFFAF6F0)
                    : kLightTextSecondary,
              ),
              trackColor: WidgetStateProperty.resolveWith(
                (states) => states.contains(WidgetState.selected)
                    ? kLightAppBar
                    : kLightInputBg,
              ),
            ),
            textTheme: GoogleFonts.outfitTextTheme(ThemeData.light().textTheme)
                .apply(
                  bodyColor: kLightTextPrimary,
                  displayColor: kLightTextPrimary,
                ),
            pageTransitionsTheme: pageTransitions,
            snackBarTheme: SnackBarThemeData(
              behavior: SnackBarBehavior.floating,
              backgroundColor: const Color(0xFF5E4B3C),
              contentTextStyle: GoogleFonts.outfit(color: const Color(0xFFFAF6F0)),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(12),
                side: BorderSide(
                  color: const Color(0xFFB5935A).withValues(alpha: 0.35),
                ),
              ),
            ),
          ),
          darkTheme: ThemeData.dark().copyWith(
            scaffoldBackgroundColor:
                useAmoled ? kAmoledBackground : kBackground,
            appBarTheme: AppBarTheme(
              backgroundColor: useAmoled ? kAmoledAppBar : kSentMessage,
              foregroundColor: Colors.white,
              elevation: 0,
              scrolledUnderElevation: 0,
              surfaceTintColor: Colors.transparent,
            ),
            textTheme: GoogleFonts.outfitTextTheme(ThemeData.dark().textTheme)
                .apply(
                  bodyColor: useAmoled ? kAmoledTextPrimary : kTextPrimary,
                  displayColor: useAmoled ? kAmoledTextPrimary : kTextPrimary,
                ),
            pageTransitionsTheme: pageTransitions,
            snackBarTheme: SnackBarThemeData(
              behavior: SnackBarBehavior.floating,
              backgroundColor: useAmoled ? kAmoledSurface : kSurface,
              contentTextStyle: GoogleFonts.outfit(
                color: useAmoled ? kAmoledTextPrimary : kTextPrimary,
              ),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(12),
                side: BorderSide(
                  color: useAmoled ? kAmoledBorder : kInputBorder,
                ),
              ),
            ),
          ),
          title: AppConstants.appName,
          builder: (context, child) {
            final baseChild = child ?? const SizedBox.shrink();
            Widget content = baseChild;
            if (kIsWeb && MediaQuery.sizeOf(context).width > 1520) {
              content = ColoredBox(
                color: isDark ? const Color(0xFF060811) : const Color(0xFFDED2BE),
                child: Center(
                  child: Container(
                    constraints: const BoxConstraints(maxWidth: 1480),
                    margin: const EdgeInsets.symmetric(vertical: 12),
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(
                        color: isDark ? kInputBorder : const Color(0xFFC8D5EA),
                        width: 1,
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.black.withValues(alpha: isDark ? 0.55 : 0.14),
                          blurRadius: 32,
                          offset: const Offset(0, 12),
                        ),
                      ],
                    ),
                    clipBehavior: Clip.antiAlias,
                    child: baseChild,
                  ),
                ),
              );
            }
            return Stack(
              children: [
                content,
                const CallOverlay(),
              ],
            );
          },
          home: AuthService.instance.isLoggedIn
              ? MyHomePage(toggleTheme: AppState.instance.toggleTheme)
              : LoginPage(toggleTheme: AppState.instance.toggleTheme),
        );
      },
      ),
    );
  }
}
