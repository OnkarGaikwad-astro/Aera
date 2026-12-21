import 'dart:math' as math;
import 'dart:ui' as ui;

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

String _extractCleanMessageText(
  String rawBody, {
  bool hasImage = false,
  bool showPreview = true,
}) {
  if (!showPreview) {
    return hasImage ? 'Sent a photo' : 'New message';
  }
  final trimmedBody = rawBody.trim();
  if (trimmedBody.isEmpty) {
    return hasImage ? 'Sent a photo' : '';
  }
  final cleaned = MessageParser.formatLastMessagePreview(trimmedBody);
  if (hasImage && (cleaned == 'Photo' || cleaned.isEmpty)) {
    return 'Sent a photo';
  }
  return cleaned;
}

String _resolveSenderName(Map<String, dynamic> data, String fallbackTitle) {
  final explicit = data['sender_name']?.toString().trim() ?? '';
  if (explicit.isNotEmpty) return explicit;
  final sub = data['subtitle']?.toString().trim() ?? '';
  if (sub.isNotEmpty) {
    return sub
        .replaceFirst(' sent a message', '')
        .replaceFirst(' shared a photo', '')
        .trim();
  }
  return fallbackTitle;
}

String _buildNotificationTitle({
  required String rawTitle,
  required String senderName,
  required bool isGroup,
}) {
  if (!isGroup) return rawTitle;
  if (senderName.isEmpty || senderName == rawTitle) return rawTitle;
  return '$senderName  ~{$rawTitle}';
}

int _notificationIdFor(String key) {
  if (key.isEmpty) return 1001;
  return key.hashCode & 0x7fffffff;
}

Future<Uint8List?> _loadImageBytes(
  String? url, {
  bool checkAvatarCache = false,
  Duration timeout = const Duration(seconds: 4),
}) async {
  if (url == null || !url.startsWith('http')) return null;
  if (checkAvatarCache) {
    final cached = AvatarCacheService.instance.getCachedBytes(url);
    if (cached != null && cached.isNotEmpty) return cached;
  }
  try {
    final res = await http.get(Uri.parse(url)).timeout(timeout);
    if (res.statusCode == 200 && res.bodyBytes.isNotEmpty) {
      return res.bodyBytes;
    }
  } catch (_) {}
  return null;
}

Future<Uint8List> _toRoundedRectPng(Uint8List rawBytes) async {
  try {
    final codec = await ui.instantiateImageCodec(rawBytes);
    final frame = await codec.getNextFrame();
    final src = frame.image;
    const size = 192.0;
    const radius = 52.0; // Matches app's rounded-rectangle UserAvatar

    final srcW = src.width.toDouble();
    final srcH = src.height.toDouble();
    final cropSide = math.min(srcW, srcH);
    final srcRect = Rect.fromCenter(
      center: Offset(srcW / 2, srcH / 2),
      width: cropSide,
      height: cropSide,
    );

    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    const rect = Rect.fromLTWH(0, 0, size, size);
    canvas.clipRRect(
      RRect.fromRectAndRadius(rect, const Radius.circular(radius)),
    );

    canvas.drawImageRect(
      src,
      srcRect,
      rect,
      Paint()..filterQuality = FilterQuality.high,
    );

    final picture = recorder.endRecording();
    final outImage = await picture.toImage(size.toInt(), size.toInt());
    final byteData = await outImage.toByteData(format: ui.ImageByteFormat.png);
    src.dispose();
    outImage.dispose();
    if (byteData != null) {
      return byteData.buffer.asUint8List();
    }
  } catch (_) {}
  return rawBytes;
}

Future<NotificationDetails> _buildNotificationDetails({
  required String displayTitle,
  required String messageText,
  required bool isGroup,
  String? imageUrl,
  String? avatarUrl,
  bool checkAvatarCache = false,
  bool playSound = true,
  bool enableVibration = true,
}) async {
  final results = await Future.wait([
    _loadImageBytes(avatarUrl, checkAvatarCache: checkAvatarCache),
    _loadImageBytes(imageUrl, timeout: const Duration(seconds: 5)),
  ]);

  final rawAvatar = results[0];
  final photoBytes = results[1];
  final roundedAvatar =
      rawAvatar != null ? await _toRoundedRectPng(rawAvatar) : null;

  final avatarBitmap =
      roundedAvatar != null ? ByteArrayAndroidBitmap(roundedAvatar) : null;
  final photoBitmap =
      photoBytes != null ? ByteArrayAndroidBitmap(photoBytes) : null;

  final StyleInformation style = photoBitmap != null
      ? BigPictureStyleInformation(
          photoBitmap,
          largeIcon: avatarBitmap,
          hideExpandedLargeIcon: false,
          contentTitle: displayTitle,
          summaryText: messageText,
        )
      : BigTextStyleInformation(
          messageText,
          contentTitle: displayTitle,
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
  final imageUrl = message.data['image_url']?.toString();
  final avatarUrl = message.data['sender_pic']?.toString();
  final body =
      message.data['body']?.toString() ?? message.notification?.body ?? '';
  final hasImage = imageUrl != null && imageUrl.isNotEmpty;
  if (body.trim().isEmpty && !hasImage) {
    return;
  }

  final rawTitle = message.data['title']?.toString() ??
      message.notification?.title ??
      AppConstants.appName;
  final isGroup = sendId.isNotEmpty && !sendId.contains('@');
  final senderName = _resolveSenderName(message.data, rawTitle);
  final displayTitle = _buildNotificationTitle(
    rawTitle: rawTitle,
    senderName: senderName,
    isGroup: isGroup,
  );
  final messageText = _extractCleanMessageText(body, hasImage: hasImage);
  if (messageText.trim().isEmpty) return;

  final details = await _buildNotificationDetails(
    displayTitle: displayTitle,
    messageText: messageText,
    isGroup: isGroup,
    imageUrl: imageUrl,
    avatarUrl: avatarUrl,
  );

  await flnBg.show(
    _notificationIdFor(chatId),
    displayTitle,
    messageText,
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

    final imageUrl = message.data['image_url']?.toString();
    final isGroup = sendId.isNotEmpty && !sendId.contains('@');
    String? avatarUrl = message.data['sender_pic']?.toString();
    if (avatarUrl == null || avatarUrl.isEmpty) {
      final contact = isGroup
          ? AppState.instance.findContactByChatId(targetChatId ?? sendId)
          : AppState.instance.findContactById(sendId);
      avatarUrl = contact?['profile_pic']?.toString();
    }
    final body =
        message.data['body']?.toString() ?? message.notification?.body ?? '';
    final hasImage = imageUrl != null && imageUrl.isNotEmpty;
    if (body.trim().isEmpty && !hasImage) {
      return;
    }

    final rawTitle = message.data['title']?.toString() ??
        message.notification?.title ??
        AppConstants.appName;
    final senderName = _resolveSenderName(message.data, rawTitle);
    final displayTitle = _buildNotificationTitle(
      rawTitle: rawTitle,
      senderName: senderName,
      isGroup: isGroup,
    );
    final showPreview = AppState.instance.notificationPreviewsEnabled.value;
    final messageText = _extractCleanMessageText(
      body,
      hasImage: hasImage,
      showPreview: showPreview,
    );
    if (messageText.trim().isEmpty) return;

    final details = await _buildNotificationDetails(
      displayTitle: displayTitle,
      messageText: messageText,
      isGroup: isGroup,
      imageUrl: showPreview ? imageUrl : null,
      avatarUrl: avatarUrl,
      checkAvatarCache: true,
      playSound: AppState.instance.soundEnabled.value,
      enableVibration: AppState.instance.hapticsEnabled.value,
    );

    await _plugin.show(
      _notificationIdFor(targetChatId ?? sendId),
      displayTitle,
      messageText,
      details,
      payload: sendId,
    );
  }

  Future<void> sendTestNotification() async {
    if (kIsWeb) return;
    final details = await _buildNotificationDetails(
      displayTitle: 'Aera',
      messageText: 'Notifications are configured and ready!',
      isGroup: false,
      avatarUrl: AppConstants.aiAvatarUrl,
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
