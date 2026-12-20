import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/firebase_options.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/screens/chat/group_chat_page.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';

final GlobalKey<NavigatorState> navigatorKey = GlobalKey<NavigatorState>();

String _formatNotificationBody(String rawBody, String subtitle) {
  final cleanedBody = MessageParser.formatLastMessagePreview(rawBody);
  return subtitle.trim().isNotEmpty
      ? '${subtitle.trim()}\n$cleanedBody'
      : cleanedBody;
}

int _notificationIdFor(String key) {
  if (key.isEmpty) return 1001;
  return key.hashCode & 0x7fffffff;
}

@pragma('vm:entry-point')
Future<void> firebaseMessagingBackgroundHandler(RemoteMessage message) async {
  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);

  final flnBg = FlutterLocalNotificationsPlugin();
  const androidInit = AndroidInitializationSettings('@mipmap/ic_launcher');
  await flnBg.initialize(const InitializationSettings(android: androidInit));

  const androidDetails = AndroidNotificationDetails(
    AppConstants.notificationChannelId,
    AppConstants.notificationChannelName,
    channelDescription: AppConstants.notificationChannelDesc,
    importance: Importance.max,
    priority: Priority.high,
  );

  final sendId = message.data['send_id']?.toString() ?? '';
  final chatId = message.data['chat_id']?.toString() ?? sendId;
  final subtitle = message.data['subtitle']?.toString() ?? '';
  final body = message.notification?.body ?? message.data['body']?.toString() ?? '';
  final displayBody = _formatNotificationBody(body, subtitle);

  await flnBg.show(
    _notificationIdFor(chatId),
    message.notification?.title ??
        message.data['title']?.toString() ??
        AppConstants.appName,
    displayBody,
    const NotificationDetails(android: androidDetails),
    payload: sendId,
  );
}

class NotificationService {
  NotificationService._();
  static final NotificationService instance = NotificationService._();

  final FlutterLocalNotificationsPlugin _plugin =
      FlutterLocalNotificationsPlugin();
  bool _initialized = false;
  String? _activeChatId;

  String? get activeChatId => _activeChatId;

  void setActiveChat(String? chatId) {
    _activeChatId = chatId;
  }

  Future<void> initialize() async {
    if (kIsWeb) return;
    if (_initialized) return;
    _initialized = true;

    const androidInit = AndroidInitializationSettings('@mipmap/ic_launcher');
    await _plugin.initialize(
      const InitializationSettings(android: androidInit),
      onDidReceiveNotificationResponse: (NotificationResponse response) {
        navigateToSendId(response.payload);
      },
    );

    const channel = AndroidNotificationChannel(
      AppConstants.notificationChannelId,
      AppConstants.notificationChannelName,
      description: AppConstants.notificationChannelDesc,
      importance: Importance.high,
    );

    await _plugin
        .resolvePlatformSpecificImplementation<
          AndroidFlutterLocalNotificationsPlugin
        >()
        ?.createNotificationChannel(channel);

    FirebaseMessaging.onBackgroundMessage(firebaseMessagingBackgroundHandler);

    final launchDetails = await _plugin.getNotificationAppLaunchDetails();
    final launchPayload = launchDetails?.notificationResponse?.payload;
    if (launchDetails?.didNotificationLaunchApp == true &&
        launchPayload != null &&
        launchPayload.isNotEmpty) {
      navigateToSendId(launchPayload);
    }
  }

  Future<void> requestPermission() async {
    if (kIsWeb) return;
    await FirebaseMessaging.instance.requestPermission();
  }

  String? _resolveTargetChatId(String? sendId, String? chatId) {
    if (chatId != null && chatId.isNotEmpty) return chatId;
    if (sendId == null || sendId.isEmpty) return null;
    if (!sendId.contains('@')) return sendId;
    final me = AuthService.instance.currentEmail;
    if (me == null || me.isEmpty) return null;
    return MessageParser.buildChatId(me, sendId);
  }

  Future<void> showForegroundNotification(RemoteMessage message) async {
    if (kIsWeb) return;
    if (!AppState.instance.inAppNotifications.value) return;

    final sendId = message.data['send_id']?.toString() ?? '';
    final targetChatId = _resolveTargetChatId(
      sendId,
      message.data['chat_id']?.toString(),
    );

    // Suppress foreground banner if user is already viewing this chat
    if (_activeChatId != null &&
        targetChatId != null &&
        _activeChatId == targetChatId) {
      return;
    }

    final subtitle = message.data['subtitle']?.toString() ?? '';
    final body =
        message.notification?.body ?? message.data['body']?.toString() ?? '';
    final displayBody = _formatNotificationBody(body, subtitle);
    final title = message.notification?.title ??
        message.data['title']?.toString() ??
        AppConstants.appName;

    await _plugin.show(
      _notificationIdFor(targetChatId ?? sendId),
      title,
      displayBody,
      const NotificationDetails(
        android: AndroidNotificationDetails(
          AppConstants.notificationChannelId,
          AppConstants.notificationChannelName,
          channelDescription: AppConstants.notificationChannelDesc,
          importance: Importance.max,
          priority: Priority.high,
        ),
      ),
      payload: sendId,
    );
  }

  void handleNotificationNavigation(RemoteMessage message) {
    navigateToSendId(message.data['send_id']?.toString());
  }

  void navigateToSendId(String? sendId) {
    if (sendId == null || sendId.isEmpty) return;

    void pushRoute() {
      final nav = navigatorKey.currentState;
      if (nav == null) return;
      final targetChatId = _resolveTargetChatId(sendId, null);
      if (targetChatId != null && _activeChatId == targetChatId) return;

      if (sendId.contains('@')) {
        nav.push(
          MaterialPageRoute(builder: (_) => ChatPage(contactId: sendId)),
        );
      } else {
        nav.push(
          MaterialPageRoute(builder: (_) => GroupChatPage(chatId: sendId)),
        );
      }
    }

    if (navigatorKey.currentState != null) {
      pushRoute();
    } else {
      WidgetsBinding.instance.addPostFrameCallback((_) => pushRoute());
    }
  }
}
