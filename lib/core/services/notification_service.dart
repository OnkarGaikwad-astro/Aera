import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/firebase_options.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/screens/chat/group_chat_page.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';

final GlobalKey<NavigatorState> navigatorKey = GlobalKey<NavigatorState>();

@pragma('vm:entry-point')
Future<void> firebaseMessagingBackgroundHandler(RemoteMessage message) async {
  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);

  final flnBg = FlutterLocalNotificationsPlugin();
  const androidInit = AndroidInitializationSettings('@mipmap/ic_launcher');
  await flnBg.initialize(const InitializationSettings(android: androidInit));

  const androidDetails = AndroidNotificationDetails(
    AppConstants.notificationChannelId,
    AppConstants.notificationChannelName,
    importance: Importance.max,
    priority: Priority.high,
  );

  final subtitle = message.data['subtitle'] ?? '';
  final body = message.notification?.body ?? '';
  final displayBody = subtitle.toString().isNotEmpty ? '$subtitle\n$body' : body;

  await flnBg.show(
    DateTime.now().millisecondsSinceEpoch ~/ 1000,
    message.notification?.title ?? AppConstants.appName,
    displayBody,
    const NotificationDetails(android: androidDetails),
  );
}

class NotificationService {
  NotificationService._();
  static final NotificationService instance = NotificationService._();

  final FlutterLocalNotificationsPlugin _plugin =
      FlutterLocalNotificationsPlugin();
  bool _initialized = false;

  Future<void> initialize() async {
    if (kIsWeb) return;
    if (_initialized) return;
    _initialized = true;

    const androidInit = AndroidInitializationSettings('@mipmap/ic_launcher');
    await _plugin.initialize(const InitializationSettings(android: androidInit));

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
  }

  Future<void> requestPermission() async {
    if (kIsWeb) return;
    await FirebaseMessaging.instance.requestPermission();
  }

  Future<void> showForegroundNotification(RemoteMessage message) async {
    if (kIsWeb) return;
    final subtitle = message.data['subtitle'] ?? '';
    final body = message.notification?.body ?? '';
    final displayBody =
        subtitle.toString().isNotEmpty ? '$subtitle\n$body' : body;

    await _plugin.show(
      DateTime.now().millisecondsSinceEpoch ~/ 1000,
      message.notification?.title ?? AppConstants.appName,
      displayBody,
      const NotificationDetails(
        android: AndroidNotificationDetails(
          AppConstants.notificationChannelId,
          AppConstants.notificationChannelName,
          importance: Importance.max,
          priority: Priority.high,
        ),
      ),
    );
  }

  void handleNotificationNavigation(RemoteMessage message) {
    final sendId = message.data['send_id']?.toString();
    if (sendId == null || sendId.isEmpty) return;

    if (sendId.contains('@')) {
      navigatorKey.currentState?.push(
        MaterialPageRoute(builder: (_) => ChatPage(contactId: sendId)),
      );
    } else {
      navigatorKey.currentState?.push(
        MaterialPageRoute(builder: (_) => GroupChatPage(chatId: sendId)),
      );
    }
  }
}
