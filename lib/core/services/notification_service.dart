import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/avatar_cache_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/firebase_options.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/screens/chat/group_chat_page.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';
import 'package:http/http.dart' as http;

final GlobalKey<NavigatorState> navigatorKey = GlobalKey<NavigatorState>();

String _formatNotificationBody(
  String rawBody,
  String subtitle, {
  bool hasImage = false,
  bool showPreview = true,
}) {
  if (!showPreview) {
    final trimmedSub = subtitle.trim();
    if (hasImage) {
      return trimmedSub.isNotEmpty
          ? trimmedSub.replaceFirst('sent a message', 'shared a photo')
          : 'Sent a photo';
    }
    return trimmedSub.isNotEmpty ? trimmedSub : 'New message';
  }

  final trimmedBody = rawBody.trim();
  final cleaned = trimmedBody.isNotEmpty
      ? MessageParser.formatLastMessagePreview(trimmedBody)
      : '';
  final isGenericPhoto =
      hasImage &&
      (cleaned == 'Photo' || cleaned == 'Sent a photo' || cleaned.isEmpty);
  final trimmedSub = subtitle.trim();

  if (isGenericPhoto) {
    if (trimmedSub.isNotEmpty) {
      return trimmedSub.replaceFirst('sent a message', 'shared a photo');
    }
    return 'Sent a photo';
  }

  if (cleaned.isEmpty) return trimmedSub;
  return trimmedSub.isNotEmpty ? '$trimmedSub\n$cleaned' : cleaned;
}

int _notificationIdFor(String key) {
  if (key.isEmpty) return 1001;
  return key.hashCode & 0x7fffffff;
}

Future<ByteArrayAndroidBitmap?> _loadBitmap(
  String? url, {
  bool checkAvatarCache = false,
  Duration timeout = const Duration(seconds: 4),
}) async {
  if (url == null || !url.startsWith('http')) return null;
  if (checkAvatarCache) {
    final cached = AvatarCacheService.instance.getCachedBytes(url);
    if (cached != null && cached.isNotEmpty) {
      return ByteArrayAndroidBitmap(cached);
    }
  }
  try {
    final res = await http.get(Uri.parse(url)).timeout(timeout);
    if (res.statusCode == 200 && res.bodyBytes.isNotEmpty) {
      return ByteArrayAndroidBitmap(res.bodyBytes);
    }
  } catch (_) {}
  return null;
}

Future<NotificationDetails> _buildNotificationDetails({
  required String title,
  required String body,
  required bool isGroup,
  String? imageUrl,
  String? senderPicUrl,
  bool checkAvatarCache = false,
  bool playSound = true,
  bool enableVibration = true,
}) async {
  final results = await Future.wait([
    _loadBitmap(senderPicUrl, checkAvatarCache: checkAvatarCache),
    _loadBitmap(imageUrl, timeout: const Duration(seconds: 5)),
  ]);

  final avatarBitmap = results[0];
  final photoBitmap = results[1];

  final StyleInformation style = photoBitmap != null
      ? BigPictureStyleInformation(
          photoBitmap,
          largeIcon: avatarBitmap,
          hideExpandedLargeIcon: false,
          contentTitle: title,
          summaryText: body,
        )
      : BigTextStyleInformation(
          body,
          contentTitle: title,
          summaryText: isGroup ? 'Group' : 'Direct message',
        );

  return NotificationDetails(
    android: AndroidNotificationDetails(
      AppConstants.notificationChannelId,
      AppConstants.notificationChannelName,
      channelDescription: AppConstants.notificationChannelDesc,
      importance: Importance.max,
      priority: Priority.high,
      color: kPrimaryVariant,
      category: AndroidNotificationCategory.message,
      groupKey: 'aera_messages',
      subText: isGroup ? 'Group' : null,
      largeIcon: avatarBitmap ?? photoBitmap,
      styleInformation: style,
      playSound: playSound,
      enableVibration: enableVibration,
    ),
  );
}

@pragma('vm:entry-point')
Future<void> firebaseMessagingBackgroundHandler(RemoteMessage message) async {
  // If FCM already included a system `notification` block, Android OS already
  // displays it automatically—skip showing a second duplicate notification.
  if (message.notification != null) return;

  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);

  final senderId = message.data['sender_id']?.toString() ?? '';
  final me = FirebaseAuth.instance.currentUser?.email ?? '';
  if (senderId.isNotEmpty && me.isNotEmpty && senderId == me) {
    return;
  }

  final flnBg = FlutterLocalNotificationsPlugin();
  const androidInit = AndroidInitializationSettings('@mipmap/ic_launcher');
  await flnBg.initialize(const InitializationSettings(android: androidInit));

  final sendId = message.data['send_id']?.toString() ?? '';
  final chatId = message.data['chat_id']?.toString() ?? sendId;
  final subtitle = message.data['subtitle']?.toString() ?? '';
  final imageUrl = message.data['image_url']?.toString();
  final senderPic = message.data['sender_pic']?.toString();
  final body =
      message.data['body']?.toString() ?? message.notification?.body ?? '';
  final hasImage = imageUrl != null && imageUrl.isNotEmpty;
  if (body.trim().isEmpty && !hasImage && subtitle.trim().isEmpty) {
    return;
  }

  final title = message.data['title']?.toString() ??
      message.notification?.title ??
      AppConstants.appName;
  final displayBody = _formatNotificationBody(
    body,
    subtitle,
    hasImage: hasImage,
  );
  if (displayBody.trim().isEmpty) return;

  final isGroup = sendId.isNotEmpty && !sendId.contains('@');
  final details = await _buildNotificationDetails(
    title: title,
    body: displayBody,
    isGroup: isGroup,
    imageUrl: imageUrl,
    senderPicUrl: senderPic,
  );

  await flnBg.show(
    _notificationIdFor(chatId),
    title,
    displayBody,
    details,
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

    final senderId = message.data['sender_id']?.toString() ?? '';
    final me = AuthService.instance.currentEmail ?? '';
    if (senderId.isNotEmpty && me.isNotEmpty && senderId == me) {
      return;
    }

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
    final imageUrl = message.data['image_url']?.toString();
    final senderPic = message.data['sender_pic']?.toString();
    final body =
        message.data['body']?.toString() ?? message.notification?.body ?? '';
    final hasImage = imageUrl != null && imageUrl.isNotEmpty;
    if (body.trim().isEmpty && !hasImage && subtitle.trim().isEmpty) {
      return;
    }

    final title = message.data['title']?.toString() ??
        message.notification?.title ??
        AppConstants.appName;
    final showPreview = AppState.instance.notificationPreviewsEnabled.value;
    final displayBody = _formatNotificationBody(
      body,
      subtitle,
      hasImage: hasImage,
      showPreview: showPreview,
    );
    if (displayBody.trim().isEmpty) return;

    final isGroup = sendId.isNotEmpty && !sendId.contains('@');
    final details = await _buildNotificationDetails(
      title: title,
      body: displayBody,
      isGroup: isGroup,
      imageUrl: showPreview ? imageUrl : null,
      senderPicUrl: senderPic,
      checkAvatarCache: true,
      playSound: AppState.instance.soundEnabled.value,
      enableVibration: AppState.instance.hapticsEnabled.value,
    );

    await _plugin.show(
      _notificationIdFor(targetChatId ?? sendId),
      title,
      displayBody,
      details,
      payload: sendId,
    );
  }

  Future<void> sendTestNotification() async {
    if (kIsWeb) return;
    final details = await _buildNotificationDetails(
      title: 'Aera',
      body: 'Notifications are configured and ready!',
      isGroup: false,
      senderPicUrl: AppConstants.aiAvatarUrl,
      checkAvatarCache: true,
      playSound: AppState.instance.soundEnabled.value,
      enableVibration: AppState.instance.hapticsEnabled.value,
    );
    await _plugin.show(
      9999,
      'Aera',
      'Notifications are configured and ready!',
      details,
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
