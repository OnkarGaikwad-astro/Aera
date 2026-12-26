import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/vault_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/chat/typing_indicator.dart';
import 'package:aera/widgets/online_buddy_badge.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class ContactTile extends StatelessWidget {
  final Map<String, dynamic> contact;
  final bool isOnline;
  final bool isTyping;
  final String? typingLabel;
  final String? typingAvatarSource;
  final VoidCallback onTap;
  final VoidCallback onClearChat;
  final VoidCallback onDelete;

  const ContactTile({
    super.key,
    required this.contact,
    required this.isOnline,
    this.isTyping = false,
    this.typingLabel,
    this.typingAvatarSource,
    required this.onTap,
    required this.onClearChat,
    required this.onDelete,
  });

  bool _isLastMessageSeen(Map<String, dynamic> allChats) {
    final userEmail = AuthService.instance.currentEmail;
    if (userEmail == null) return true;

    final chatsMap = allChats['chats'];
    if (chatsMap is! Map) return true;

    final chatObj = chatsMap[contact['chat_id']];
    if (chatObj is! Map) return true;

    final count = (chatObj['message_count'] as num?)?.toInt() ?? 0;
    final messages = chatObj['messages'];
    if (count == 0 || messages is! List || messages.isEmpty) return true;

    final lastMsg = messages.last;
    if (lastMsg is! Map) return true;

    final seenMap = MessageParser.decodeSeenMap(lastMsg['msg_seen']);
    if (!seenMap.containsKey(userEmail)) return true;
    return seenMap[userEmail] == true;
  }

  int _unreadCount(Map<String, dynamic> allChats) {
    final userEmail = AuthService.instance.currentEmail;
    if (userEmail == null) return 0;

    final chatsMap = allChats['chats'];
    if (chatsMap is! Map) return 0;

    final chatObj = chatsMap[contact['chat_id']];
    if (chatObj is! Map) return 0;

    final messages = chatObj['messages'];
    if (messages is! List || messages.isEmpty) return 0;

    int unread = 0;
    for (int i = messages.length - 1; i >= 0; i--) {
      final msg = messages[i];
      if (msg is! Map) continue;
      final seenMap = MessageParser.decodeSeenMap(msg['msg_seen']);
      if (seenMap.containsKey(userEmail) && seenMap[userEmail] == false) {
        unread++;
      } else {
        break;
      }
    }
    return unread;
  }

  ({
    String text,
    bool isImage,
    String? imageUrl,
    bool isEncrypted,
    bool isVanish,
  }) _lastMessagePreview(
    Map<String, dynamic> allChats,
  ) {
    final chatsMap = allChats['chats'];
    if (chatsMap is Map) {
      final chatObj = chatsMap[contact['chat_id']];
      if (chatObj is Map) {
        final count = (chatObj['message_count'] as num?)?.toInt() ?? 0;
        final messages = chatObj['messages'];
        if (count > 0 && messages is List && messages.isNotEmpty) {
          final last = messages.last;
          final raw = last['msg']?.toString() ?? '';
          final trimmedRaw = raw.trim();
          final type = last['type']?.toString();
          final isEncrypted = trimmedRaw.startsWith('enc:v1:');
          final isVanish = trimmedRaw.startsWith('{"_v":1,');
          final img = type != 'reply'
              ? MessageParser.parseImageMessage(raw, type: type)
              : null;
          if (img != null) {
            return (
              text: img.caption.isNotEmpty ? img.caption : 'Photo',
              isImage: true,
              imageUrl: img.imageUrl,
              isEncrypted: false,
              isVanish: false,
            );
          }
          final formatted = MessageParser.formatLastMessagePreview(
            raw,
            type: type,
          );
          if (formatted.startsWith('📷 ')) {
            return (
              text: formatted.substring(2).trim().isNotEmpty
                  ? formatted.substring(2).trim()
                  : 'Photo',
              isImage: true,
              imageUrl: null,
              isEncrypted: false,
              isVanish: false,
            );
          }
          return (
            text: formatted,
            isImage: formatted == 'Photo' || formatted == ' ◯ Image',
            imageUrl: null,
            isEncrypted: isEncrypted,
            isVanish: isVanish,
          );
        }
      }
    }
    final fallback = contact['last_msg']?.toString() ?? '';
    if (fallback.isEmpty) {
      return (
        text: 'Send first message',
        isImage: false,
        imageUrl: null,
        isEncrypted: false,
        isVanish: false,
      );
    }
    final trimmedFallback = fallback.trim();
    final isEncrypted = trimmedFallback.startsWith('enc:v1:');
    final isVanish = trimmedFallback.startsWith('{"_v":1,');
    final img = MessageParser.parseImageMessage(fallback);
    if (img != null) {
      return (
        text: img.caption.isNotEmpty ? img.caption : 'Photo',
        isImage: true,
        imageUrl: img.imageUrl,
        isEncrypted: false,
        isVanish: false,
      );
    }
    final formatted = MessageParser.formatLastMessagePreview(fallback);
    if (formatted.startsWith('📷 ')) {
      final cleaned = formatted.substring(2).trim();
      return (
        text: cleaned.isNotEmpty ? cleaned : 'Photo',
        isImage: true,
        imageUrl: null,
        isEncrypted: false,
        isVanish: false,
      );
    }
    return (
      text: formatted,
      isImage: formatted == 'Photo' || formatted == ' ◯ Image',
      imageUrl: null,
      isEncrypted: isEncrypted,
      isVanish: isVanish,
    );
  }

  String _lastMessageTime(Map<String, dynamic> allChats) {
    final chatsMap = allChats['chats'];
    if (chatsMap is Map) {
      final chatObj = chatsMap[contact['chat_id']];
      if (chatObj is Map) {
        final count = (chatObj['message_count'] as num?)?.toInt() ?? 0;
        final messages = chatObj['messages'];
        if (count > 0 && messages is List && messages.isNotEmpty) {
          final rawTs =
              messages.last['timestamp'] ?? messages.last['created_at'];
          return MessageParser.formatTime(rawTs);
        }
      }
    }
    return '';
  }

  void _showContactMenu(
    BuildContext context,
    Offset globalPosition, {
    required String chatId,
    required String name,
    required String profilePic,
    required bool isGroup,
  }) {
    HapticFeedback.mediumImpact();
    final c = AppThemeColors.of(context);
    final isPinned = chatId.isNotEmpty && AppState.instance.isChatPinned(chatId);
    final isMuted = chatId.isNotEmpty && AppState.instance.isChatMuted(chatId);
    final screenSize = MediaQuery.of(context).size;
    const double menuWidth = 216;
    final double left =
        globalPosition.dx.clamp(16.0, screenSize.width - menuWidth - 16);
    final double top =
        globalPosition.dy.clamp(90.0, screenSize.height - 320.0);

    showGeneralDialog<String>(
      context: context,
      barrierDismissible: true,
      barrierLabel: 'Contact actions',
      barrierColor: Colors.black45,
      transitionDuration: const Duration(milliseconds: 150),
      pageBuilder: (dialogContext, _, _) {
        return Stack(
          children: [
            Positioned(
              left: left,
              top: top,
              width: menuWidth,
              child: Material(
                color: Colors.transparent,
                child: Container(
                  decoration: BoxDecoration(
                    color: c.surface,
                    borderRadius: BorderRadius.circular(18),
                    border: Border.all(color: c.border, width: 1),
                    boxShadow: const [
                      BoxShadow(
                        color: Colors.black45,
                        blurRadius: 18,
                        offset: Offset(0, 8),
                      ),
                    ],
                  ),
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 14,
                          vertical: 7,
                        ),
                        child: Row(
                          children: [
                            Icon(
                              isGroup
                                  ? Icons.group_outlined
                                  : Icons.person_outline_rounded,
                              size: 14,
                              color: c.textSecondary,
                            ),
                            const SizedBox(width: 7),
                            Expanded(
                              child: Text(
                                name,
                                overflow: TextOverflow.ellipsis,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 12,
                                  color: c.textSecondary,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                      Divider(
                        height: 1,
                        thickness: 0.8,
                        color: c.divider,
                      ),
                      _ContactMenuTile(
                        icon: Icons.chat_bubble_outline_rounded,
                        iconColor: c.textPrimary,
                        label: 'Open Chat',
                        onTap: () => Navigator.pop(dialogContext, 'open'),
                      ),
                      if (chatId.isNotEmpty) ...[
                        _ContactMenuTile(
                          icon: isPinned
                              ? Icons.push_pin_rounded
                              : Icons.push_pin_outlined,
                          iconColor: c.textPrimary,
                          label: isPinned ? 'Unpin Chat' : 'Pin Chat',
                          onTap: () => Navigator.pop(dialogContext, 'pin'),
                        ),
                        _ContactMenuTile(
                          icon: isMuted
                              ? Icons.notifications_active_outlined
                              : Icons.notifications_off_outlined,
                          iconColor: c.textPrimary,
                          label: isMuted ? 'Unmute' : 'Mute',
                          onTap: () => Navigator.pop(dialogContext, 'mute'),
                        ),
                      ],
                      _ContactMenuTile(
                        icon: Icons.account_circle_outlined,
                        iconColor: c.textPrimary,
                        label: 'View Photo',
                        onTap: () => Navigator.pop(dialogContext, 'photo'),
                      ),
                      _ContactMenuTile(
                        icon: Icons.cleaning_services_outlined,
                        iconColor: c.textSecondary,
                        label: 'Clear Chat',
                        textColor: c.textSecondary,
                        onTap: () => Navigator.pop(dialogContext, 'clear'),
                      ),
                      Padding(
                        padding: const EdgeInsets.symmetric(vertical: 2),
                        child: Divider(
                          height: 1,
                          thickness: 0.8,
                          color: c.divider,
                        ),
                      ),
                      _ContactMenuTile(
                        icon: isGroup
                            ? Icons.exit_to_app_rounded
                            : Icons.person_remove_outlined,
                        iconColor: const Color(0xFFD96B6B),
                        label: isGroup ? 'Leave Group' : 'Remove Contact',
                        textColor: const Color(0xFFD96B6B),
                        onTap: () => Navigator.pop(dialogContext, 'delete'),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        );
      },
      transitionBuilder: (_, animation, _, child) {
        final curved = CurvedAnimation(
          parent: animation,
          curve: Curves.easeOutCubic,
        );
        return FadeTransition(
          opacity: animation,
          child: ScaleTransition(
            scale: Tween<double>(begin: 0.94, end: 1.0).animate(curved),
            alignment: Alignment.topLeft,
            child: child,
          ),
        );
      },
    ).then((value) async {
      if (value == 'open') {
        onTap();
      } else if (value == 'pin' && chatId.isNotEmpty) {
        AppState.instance.togglePinChat(chatId);
      } else if (value == 'mute' && chatId.isNotEmpty) {
        AppState.instance.toggleMuteChat(chatId);
      } else if (value == 'photo' && context.mounted) {
        showProfileImageDialog(
          context,
          imageUrl: profilePic,
          name: name,
          heroTag: name,
        );
      } else if (value == 'clear') {
        onClearChat();
      } else if (value == 'delete' && context.mounted) {
        final c = AppThemeColors.of(context);
        final confirmed = await showDialog<bool>(
          context: context,
          builder: (ctx) => AlertDialog(
            backgroundColor: c.surface,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(18),
              side: BorderSide(color: c.border),
            ),
            title: Text(
              isGroup ? 'Leave Group' : 'Remove Contact',
              style: GoogleFonts.josefinSans(
                fontWeight: FontWeight.w600,
                color: c.textPrimary,
              ),
            ),
            content: Text(
              isGroup
                  ? 'Leave "$name"?'
                  : 'Remove "$name" and clear all chat messages?',
              style: GoogleFonts.josefinSans(
                color: c.textSecondary,
                fontSize: 14,
              ),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(ctx, false),
                child: Text(
                  'Cancel',
                  style: GoogleFonts.josefinSans(color: c.textSecondary),
                ),
              ),
              TextButton(
                onPressed: () => Navigator.pop(ctx, true),
                child: Text(
                  isGroup ? 'Leave' : 'Remove',
                  style: GoogleFonts.josefinSans(
                    color: const Color(0xFFD96B6B),
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        );
        if (confirmed == true) {
          onDelete();
        }
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final userEmail = AuthService.instance.currentEmail;
    final name = contact['name']?.toString() ?? 'Unknown';
    final profilePic =
        contact['profile_pic']?.toString() ?? AppConstants.defaultAvatarUrl;
    final chatId = contact['chat_id']?.toString() ?? '';
    final contactId = contact['id']?.toString() ?? '';
    final isGroup = contact['group'] == true;

    return ValueListenableBuilder<Map<String, dynamic>>(
      valueListenable: AppState.instance.allChats,
      builder: (_, allChats, _) {
        final unread = _unreadCount(allChats);
        final msgSeen = unread == 0 && _isLastMessageSeen(allChats);
        final unreadBadgeCount = unread > 0 ? unread : 1;
        final preview = _lastMessagePreview(allChats);
        final timeText = _lastMessageTime(allChats);

        final tileColor = c.isDark
            ? (c.isAmoled ? kAmoledSurface : kPrimary.withValues(alpha: 0.78))
            : kLightSurface;

        return Padding(
          padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 3.5),
          child: Material(
            color: tileColor,
            elevation: c.isDark ? 0 : 0.8,
            shadowColor: const Color(0xFF2C2017).withValues(alpha: 0.14),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(14),
              side: c.isDark
                  ? BorderSide.none
                  : BorderSide(
                      color: kLightBorder.withValues(alpha: 0.72),
                      width: 0.9,
                    ),
            ),
            clipBehavior: Clip.antiAlias,
            child: InkWell(
              borderRadius: BorderRadius.circular(14),
              splashColor: kPrimaryVariant.withValues(alpha: 0.14),
              highlightColor: kPrimaryVariant.withValues(alpha: 0.08),
              onTap: () {
                HapticFeedback.selectionClick();
                onTap();
              },
              onLongPress: () {},
              child: GestureDetector(
                behavior: HitTestBehavior.translucent,
                onLongPressStart: (details) => _showContactMenu(
                  context,
                  details.globalPosition,
                  chatId: chatId,
                  name: name,
                  profilePic: profilePic,
                  isGroup: isGroup,
                ),
                child: SizedBox(
                  width: double.infinity,
                  height: 60,
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 10),
                    child: Row(
                      children: [
                        GestureDetector(
                          onTap: () {
                            HapticFeedback.selectionClick();
                            showProfileImageDialog(
                              context,
                              imageUrl: profilePic,
                              name: name,
                              heroTag: name,
                            );
                          },
                          child: Stack(
                            clipBehavior: Clip.none,
                            children: [
                              Hero(
                                tag: chatId.isNotEmpty ? chatId : contactId,
                                child: UserAvatar(
                                  imageUrl: profilePic,
                                  size: 44,
                                  borderRadius: 12,
                                ),
                              ),
                              if (isGroup)
                                Positioned(
                                  right: -2,
                                  bottom: -2,
                                  child: Container(
                                    width: 16,
                                    height: 16,
                                    decoration: BoxDecoration(
                                      color: kPrimaryVariant,
                                      shape: BoxShape.circle,
                                      border: Border.all(
                                        color: c.isDark
                                            ? kSurface
                                            : Colors.white,
                                        width: 1.5,
                                      ),
                                    ),
                                    child: const Icon(
                                      Icons.group_rounded,
                                      size: 10,
                                      color: Colors.white,
                                    ),
                                  ),
                                )
                              else if (isOnline && contactId != userEmail)
                                Positioned(
                                  right: -5,
                                  bottom: -3,
                                  child: OnlineBuddyBadge(
                                    borderColor: c.isDark
                                        ? kSurface
                                        : Colors.white,
                                    visorColor: c.isDark
                                        ? kBackground
                                        : Colors.white,
                                    eyeColor: c.isDark
                                        ? const Color(0xFF86EFAC)
                                        : const Color(0xFF15803D),
                                  ),
                                ),
                            ],
                          ),
                        ),
                        const SizedBox(width: 12),
                        Expanded(
                          child: Column(
                            mainAxisAlignment: MainAxisAlignment.center,
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Expanded(
                                    child: Text(
                                      name,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: GoogleFonts.josefinSans(
                                        fontWeight: msgSeen
                                            ? FontWeight.w500
                                            : FontWeight.w600,
                                        fontSize: 15.5,
                                        color: c.textPrimary,
                                      ),
                                    ),
                                  ),
                                  if (chatId.isNotEmpty &&
                                      AppState.instance.isChatPinned(chatId)) ...[
                                    const SizedBox(width: 6),
                                    Icon(
                                      Icons.push_pin_rounded,
                                      size: 13,
                                      color: c.textSecondary,
                                    ),
                                  ],
                                  if (chatId.isNotEmpty &&
                                      VaultService.instance.isEnabled(chatId)) ...[
                                    const SizedBox(width: 5),
                                    Icon(
                                      Icons.shield_outlined,
                                      size: 12.5,
                                      color: c.textSecondary,
                                    ),
                                  ],
                                  if (chatId.isNotEmpty &&
                                      AppState.instance.getVanishSeconds(chatId) > 0) ...[
                                    const SizedBox(width: 5),
                                    Icon(
                                      Icons.timer_outlined,
                                      size: 12.5,
                                      color: c.textSecondary,
                                    ),
                                  ],
                                  if (chatId.isNotEmpty &&
                                      AppState.instance.isChatMuted(chatId)) ...[
                                    const SizedBox(width: 5),
                                    Icon(
                                      Icons.volume_off_rounded,
                                      size: 13,
                                      color: c.textSecondary,
                                    ),
                                  ],
                                  if (timeText.isNotEmpty) ...[
                                    const SizedBox(width: 8),
                                    Text(
                                      timeText,
                                      style: GoogleFonts.spaceGrotesk(
                                        fontSize: 11,
                                        color: msgSeen
                                            ? c.textSecondary
                                            : (c.isDark
                                                ? kPendingBubbleColor
                                                : kPrimaryVariant),
                                        fontWeight: msgSeen
                                            ? FontWeight.w400
                                            : FontWeight.w600,
                                      ),
                                    ),
                                  ],
                                ],
                              ),
                              const SizedBox(height: 5),
                              Row(
                                children: [
                                  Expanded(
                                    child: isTyping
                                        ? (isGroup
                                            ? Row(
                                                mainAxisSize: MainAxisSize.min,
                                                children: [
                                                  if (typingAvatarSource !=
                                                          null &&
                                                      typingAvatarSource!
                                                          .isNotEmpty) ...[
                                                    Container(
                                                      width: 16,
                                                      height: 16,
                                                      padding:
                                                          const EdgeInsets.all(
                                                        1,
                                                      ),
                                                      decoration: BoxDecoration(
                                                        shape: BoxShape.circle,
                                                        border: Border.all(
                                                          color: c.isDark
                                                              ? const Color(
                                                                      0xFF4ADE80)
                                                                  .withValues(
                                                                      alpha:
                                                                          0.75)
                                                              : const Color(
                                                                      0xFF16A34A)
                                                                  .withValues(
                                                                      alpha:
                                                                          0.75),
                                                          width: 1,
                                                        ),
                                                      ),
                                                      child: typingAvatarSource!
                                                              .startsWith(
                                                                  'asset:')
                                                          ? ClipOval(
                                                              child: Container(
                                                                color: Colors
                                                                    .white,
                                                                padding:
                                                                    const EdgeInsets
                                                                        .all(
                                                                  1.2,
                                                                ),
                                                                child:
                                                                    Image.asset(
                                                                  typingAvatarSource!
                                                                      .substring(
                                                                    6,
                                                                  ),
                                                                  fit: BoxFit
                                                                      .contain,
                                                                ),
                                                              ),
                                                            )
                                                          : UserAvatar(
                                                              imageUrl:
                                                                  typingAvatarSource!,
                                                              size: 14,
                                                              borderRadius: 7,
                                                            ),
                                                    ),
                                                    const SizedBox(width: 5),
                                                  ],
                                                  Flexible(
                                                    child: AppBarTypingText(
                                                      text: typingLabel ??
                                                          'typing',
                                                      fontSize: 12.5,
                                                      color: c.isDark
                                                          ? const Color(
                                                              0xFF4ADE80)
                                                          : const Color(
                                                              0xFF16A34A),
                                                    ),
                                                  ),
                                                ],
                                              )
                                            : AppBarTypingText(
                                                text: typingLabel ?? 'typing',
                                                fontSize: 12.5,
                                                color: c.isDark
                                                    ? const Color(0xFF4ADE80)
                                                    : const Color(0xFF16A34A),
                                              ))
                                        : preview.isImage
                                            ? Row(
                                                mainAxisSize: MainAxisSize.min,
                                                children: [
                                                  Transform.rotate(
                                                    angle: -0.1,
                                                    child: CustomPaint(
                                                      size: const Size(15, 15),
                                                      painter:
                                                          _MiniPhotoFramePainter(
                                                        color: msgSeen
                                                            ? c.textSecondary
                                                            : (c.isDark
                                                                ? kPendingBubbleColor
                                                                : kPrimaryVariant),
                                                      ),
                                                    ),
                                                  ),
                                                  const SizedBox(width: 6),
                                                  Flexible(
                                                    child: Text(
                                                      preview.text == 'Photo'
                                                          ? 'Image'
                                                          : preview.text,
                                                      overflow:
                                                          TextOverflow.ellipsis,
                                                      maxLines: 1,
                                                      style: GoogleFonts.exo2(
                                                        fontSize: 12.5,
                                                        color: msgSeen
                                                            ? c.textSecondary
                                                            : (c.isDark
                                                                ? kTextPrimary
                                                                : kPrimaryVariant),
                                                        fontWeight: msgSeen
                                                            ? FontWeight.w400
                                                            : FontWeight.w500,
                                                      ),
                                                    ),
                                                  ),
                                                ],
                                              )
                                            : (preview.isEncrypted ||
                                                    preview.isVanish)
                                                ? Row(
                                                    mainAxisSize:
                                                        MainAxisSize.min,
                                                    children: [
                                                      Icon(
                                                        preview.isEncrypted
                                                            ? Icons
                                                                .shield_outlined
                                                            : Icons
                                                                .timer_outlined,
                                                        size: 13.5,
                                                        color: msgSeen
                                                            ? c.textSecondary
                                                            : (c.isDark
                                                                ? kPendingBubbleColor
                                                                : kPrimaryVariant),
                                                      ),
                                                      const SizedBox(width: 5),
                                                      Flexible(
                                                        child: Text(
                                                          preview.text,
                                                          overflow: TextOverflow
                                                              .ellipsis,
                                                          maxLines: 1,
                                                          style:
                                                              GoogleFonts.exo2(
                                                            fontSize: 12.5,
                                                            color: msgSeen
                                                                ? c.textSecondary
                                                                : (c.isDark
                                                                    ? kTextPrimary
                                                                    : kPrimaryVariant),
                                                            fontWeight: msgSeen
                                                                ? FontWeight
                                                                    .w400
                                                                : FontWeight
                                                                    .w500,
                                                          ),
                                                        ),
                                                      ),
                                                    ],
                                                  )
                                                : Text(
                                                    preview.text,
                                                    overflow:
                                                        TextOverflow.ellipsis,
                                                    maxLines: 1,
                                                    style: GoogleFonts.exo2(
                                                      fontSize: 12.5,
                                                      color: msgSeen
                                                          ? c.textSecondary
                                                          : (c.isDark
                                                              ? kTextPrimary
                                                              : kPrimaryVariant),
                                                      fontWeight: msgSeen
                                                          ? FontWeight.w400
                                                          : FontWeight.w500,
                                                    ),
                                                  ),
                                  ),
                                  if (!msgSeen) ...[
                                    const SizedBox(width: 8),
                                    AnimatedScale(
                                      duration: const Duration(milliseconds: 180),
                                      scale: 1.0,
                                      child: Container(
                                        constraints: const BoxConstraints(
                                          minWidth: 21,
                                          minHeight: 21,
                                        ),
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 6,
                                          vertical: 2,
                                        ),
                                        decoration: BoxDecoration(
                                          color: c.isDark
                                              ? const Color(0xFF3B94B5)
                                              : kPrimaryVariant,
                                          borderRadius:
                                              BorderRadius.circular(11),
                                        ),
                                        alignment: Alignment.center,
                                        child: Text(
                                          unreadBadgeCount > 99
                                              ? '99+'
                                              : '$unreadBadgeCount',
                                          style: GoogleFonts.spaceGrotesk(
                                            fontSize: 10.5,
                                            fontWeight: FontWeight.w700,
                                            color: Colors.white,
                                          ),
                                        ),
                                      ),
                                    ),
                                  ],
                                ],
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _ContactMenuTile extends StatelessWidget {
  final IconData icon;
  final Color iconColor;
  final String label;
  final Color? textColor;
  final VoidCallback onTap;

  const _ContactMenuTile({
    required this.icon,
    required this.iconColor,
    required this.label,
    required this.onTap,
    this.textColor,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    return InkWell(
      onTap: () {
        HapticFeedback.selectionClick();
        onTap();
      },
      borderRadius: BorderRadius.circular(10),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 9),
        child: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(6),
              decoration: BoxDecoration(
                color: c.inputBg,
                borderRadius: BorderRadius.circular(8),
              ),
              child: Icon(icon, size: 17, color: iconColor),
            ),
            const SizedBox(width: 11),
            Expanded(
              child: Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 14,
                  fontWeight: FontWeight.w500,
                  color: textColor ?? c.textPrimary,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _MiniPhotoFramePainter extends CustomPainter {
  final Color color;

  const _MiniPhotoFramePainter({required this.color});

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;

    final frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(0.8, 0.8, w - 1.6, h - 1.6),
      const Radius.circular(3.2),
    );

    canvas.drawRRect(
      frame,
      Paint()..color = color.withValues(alpha: 0.14),
    );
    canvas.drawRRect(
      frame,
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.25,
    );

    // Sun dot
    canvas.drawCircle(
      Offset(w * 0.34, h * 0.36),
      1.3,
      Paint()..color = color,
    );

    // Mountain silhouette
    final hill = Path()
      ..moveTo(w * 0.2, h * 0.8)
      ..lineTo(w * 0.48, h * 0.5)
      ..lineTo(w * 0.64, h * 0.66)
      ..lineTo(w * 0.76, h * 0.54)
      ..lineTo(w * 0.86, h * 0.8)
      ..close();
    canvas.drawPath(hill, Paint()..color = color.withValues(alpha: 0.85));
  }

  @override
  bool shouldRepaint(covariant _MiniPhotoFramePainter oldDelegate) {
    return oldDelegate.color != color;
  }
}
