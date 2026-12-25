import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/common/wallpaper_picker_sheet.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class ContactInfoPage extends StatefulWidget {
  final String contactId;

  const ContactInfoPage({super.key, required this.contactId});

  @override
  State<ContactInfoPage> createState() => _ContactInfoPageState();
}

class _ContactInfoPageState extends State<ContactInfoPage> {
  Map<String, dynamic>? _user;
  bool _isOnline = false;
  String? _lastSeen;

  @override
  void initState() {
    super.initState();
    _loadDetails();
  }

  Future<void> _loadDetails() async {
    final results = await Future.wait([
      chatApi.getUser(widget.contactId),
      chatApi.getUserPresence(widget.contactId),
      chatApi.getLastSeen(widget.contactId),
    ]);
    if (!mounted) return;
    setState(() {
      _user = results[0] as Map<String, dynamic>?;
      _isOnline = results[1] == true;
      _lastSeen = results[2] as String?;
    });
  }

  Future<void> _clearChat(String chatId) async {
    final confirmed = await _confirm(
      title: 'Clear Chat',
      message: 'Delete all messages with this contact?',
      confirmLabel: 'Clear',
    );
    if (!confirmed) return;
    await SyncQueueService.instance.enqueueClearChat(chatId: chatId);
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Chat cleared')),
      );
    }
  }

  Future<void> _removeContact() async {
    final confirmed = await _confirm(
      title: 'Remove Contact',
      message: 'Remove this contact and clear all chat messages?',
      confirmLabel: 'Remove',
    );
    if (!confirmed) return;
    final me = AuthService.instance.currentEmail;
    if (me == null) return;
    final chatId = MessageParser.buildChatId(me, widget.contactId);
    await SyncQueueService.instance.enqueueRemoveContact(
      myEmail: me,
      contactId: widget.contactId,
      chatId: chatId,
    );
    if (!mounted) return;
    Navigator.pop(context); // close ContactInfoPage
    Navigator.pop(context); // close ChatPage
  }

  Future<bool> _confirm({
    required String title,
    required String message,
    required String confirmLabel,
  }) async {
    final c = AppThemeColors.of(context);
    final result = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: c.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: BorderSide(color: c.border),
        ),
        title: Text(
          title,
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: c.textPrimary,
          ),
        ),
        content: Text(
          message,
          style: GoogleFonts.josefinSans(color: c.textSecondary, fontSize: 14),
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
              confirmLabel,
              style: GoogleFonts.josefinSans(
                color: const Color(0xFFD96B6B),
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
    return result == true;
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final cached = AppState.instance.findContactById(widget.contactId);
    final name = _user?['name']?.toString() ??
        cached?['name']?.toString() ??
        widget.contactId;
    final pic = _user?['profile_pic']?.toString() ??
        cached?['profile_pic']?.toString() ??
        AppConstants.defaultAvatarUrl;
    final bio =
        _user?['bio']?.toString() ?? cached?['bio']?.toString() ?? '';

    final me = AuthService.instance.currentEmail ?? '';
    final chatId = MessageParser.buildChatId(me, widget.contactId);
    final sharedImages = AppState.instance
        .getChatMessages(chatId)
        .map(
          (m) => MessageParser.parseImageMessage(
            m['msg']?.toString() ?? '',
            type: m['type']?.toString(),
          ),
        )
        .whereType<ParsedImageMessage>()
        .toList()
        .reversed
        .toList();

    return Scaffold(
      backgroundColor: c.isDark ? kBackground : const Color(0xFFEEF3FA),
      appBar: AppBar(
        backgroundColor: c.appBar,
        foregroundColor: Colors.white,
        elevation: 0,
        scrolledUnderElevation: 0,
        bottom: appBarDivider(context),
        leading: IconButton(
          onPressed: () => Navigator.pop(context),
          icon: const Icon(Icons.arrow_back_ios_new_rounded, size: 20),
        ),
        centerTitle: true,
        title: Text(
          'Contact Info',
          style: GoogleFonts.josefinSans(
            fontSize: 18,
            fontWeight: FontWeight.w500,
          ),
        ),
      ),
      body: ListView(
        physics: const BouncingScrollPhysics(),
        padding: const EdgeInsets.fromLTRB(16, 22, 16, 32),
        children: [
          // Profile Hero Header
          Column(
            children: [
              GestureDetector(
                onTap: () => showProfileImageDialog(
                  context,
                  imageUrl: pic,
                  name: name,
                  subtitle: widget.contactId,
                  bio: bio,
                  heroTag: name,
                ),
                child: Hero(
                  tag: name,
                  child: UserAvatar(
                    imageUrl: pic,
                    size: 102,
                    borderRadius: 28,
                  ),
                ),
              ),
              const SizedBox(height: 14),
              Text(
                name,
                textAlign: TextAlign.center,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: GoogleFonts.josefinSans(
                  fontSize: 22,
                  fontWeight: FontWeight.w600,
                  color: c.textPrimary,
                ),
              ),
              const SizedBox(height: 3),
              Text(
                widget.contactId,
                style: GoogleFonts.spaceGrotesk(
                  fontSize: 12.5,
                  color: c.textSecondary,
                ),
              ),
              const SizedBox(height: 10),
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 5,
                ),
                decoration: BoxDecoration(
                  color: c.surface,
                  borderRadius: BorderRadius.circular(20),
                  border: Border.all(color: c.border),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      Icons.circle,
                      size: 8,
                      color: _isOnline
                          ? const Color(0xFF4ADE80)
                          : c.textSecondary,
                    ),
                    const SizedBox(width: 6),
                    Text(
                      _isOnline
                          ? 'Online'
                          : (_lastSeen != null && _lastSeen!.isNotEmpty
                                ? 'Last seen ${_lastSeen!.replaceAll('\n', ' ').trim()}'
                                : 'Offline'),
                      style: GoogleFonts.spaceGrotesk(
                        fontSize: 11.5,
                        color: _isOnline
                            ? (c.isDark
                                  ? const Color(0xFF4ADE80)
                                  : const Color(0xFF16A34A))
                            : c.textSecondary,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 20),
          // Quick Actions Row
          ValueListenableBuilder<Set<String>>(
            valueListenable: AppState.instance.mutedChatIds,
            builder: (_, mutedIds, _) {
              return ValueListenableBuilder<Set<String>>(
                valueListenable: AppState.instance.pinnedChatIds,
                builder: (_, pinnedIds, _) {
                  final isMuted = mutedIds.contains(chatId);
                  final isPinned = pinnedIds.contains(chatId);
                  return Row(
                    children: [
                      Expanded(
                        child: _QuickActionPill(
                          icon: Icons.chat_bubble_outline_rounded,
                          label: 'Message',
                          onTap: () => Navigator.pop(context),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: _QuickActionPill(
                          icon: isMuted
                              ? Icons.notifications_active_outlined
                              : Icons.notifications_off_outlined,
                          label: isMuted ? 'Unmute' : 'Mute',
                          active: isMuted,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            AppState.instance.toggleMuteChat(chatId);
                          },
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: _QuickActionPill(
                          icon: isPinned
                              ? Icons.push_pin_rounded
                              : Icons.push_pin_outlined,
                          label: isPinned ? 'Unpin' : 'Pin',
                          active: isPinned,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            AppState.instance.togglePinChat(chatId);
                          },
                        ),
                      ),
                    ],
                  );
                },
              );
            },
          ),
          if (bio.isNotEmpty) ...[
            const SizedBox(height: 20),
            Padding(
              padding: const EdgeInsets.only(left: 10, bottom: 7),
              child: Text(
                'Bio',
                style: GoogleFonts.josefinSans(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: c.isDark ? c.textSecondary : kPrimaryVariant,
                ),
              ),
            ),
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(16),
              ),
              child: Text(
                bio,
                style: GoogleFonts.josefinSans(
                  fontSize: 14,
                  height: 1.45,
                  color: c.textPrimary,
                ),
              ),
            ),
          ],
          if (sharedImages.isNotEmpty) ...[
            const SizedBox(height: 20),
            Padding(
              padding: const EdgeInsets.only(left: 10, bottom: 7),
              child: Text(
                'Shared Media (${sharedImages.length})',
                style: GoogleFonts.josefinSans(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: c.isDark ? c.textSecondary : kPrimaryVariant,
                ),
              ),
            ),
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(16),
              ),
              child: SizedBox(
                height: 78,
                child: ListView.separated(
                  scrollDirection: Axis.horizontal,
                  itemCount: sharedImages.length,
                  separatorBuilder: (_, _) => const SizedBox(width: 8),
                  itemBuilder: (_, idx) {
                    final url = sharedImages[idx].imageUrl;
                    return GestureDetector(
                      onTap: () => showFullScreenImageDialog(context, url),
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(12),
                        child: CachedChatImage(
                          imageUrl: url,
                          width: 78,
                          height: 78,
                          fit: BoxFit.cover,
                        ),
                      ),
                    );
                  },
                ),
              ),
            ),
          ],
          const SizedBox(height: 22),
          Material(
            color: c.surface,
            borderRadius: BorderRadius.circular(16),
            clipBehavior: Clip.antiAlias,
            child: Column(
              children: [
                ListTile(
                  onTap: () => showWallpaperPickerSheet(
                    context,
                    title: 'Chat Wallpaper',
                    currentValue:
                        AppState.instance.getEffectiveChatBackground(chatId),
                    onSelected: (val) =>
                        AppState.instance.setChatBackground(chatId, val),
                  ),
                  leading: Icon(
                    Icons.wallpaper_rounded,
                    color: c.textPrimary,
                    size: 20,
                  ),
                  title: Text(
                    'Chat Wallpaper',
                    style: GoogleFonts.josefinSans(
                      color: c.textPrimary,
                      fontWeight: FontWeight.w500,
                      fontSize: 14.5,
                    ),
                  ),
                  trailing: Icon(
                    Icons.chevron_right_rounded,
                    color: c.textSecondary,
                    size: 20,
                  ),
                ),
                Divider(
                  height: 1,
                  thickness: 0.7,
                  indent: 52,
                  color: c.divider,
                ),
                ListTile(
                  onTap: () => _clearChat(chatId),
                  leading: Icon(
                    Icons.cleaning_services_outlined,
                    color: c.textSecondary,
                    size: 20,
                  ),
                  title: Text(
                    'Clear Chat',
                    style: GoogleFonts.josefinSans(
                      color: c.textPrimary,
                      fontWeight: FontWeight.w500,
                      fontSize: 14.5,
                    ),
                  ),
                ),
                Divider(
                  height: 1,
                  thickness: 0.7,
                  indent: 52,
                  color: c.divider,
                ),
                ListTile(
                  onTap: _removeContact,
                  leading: const Icon(
                    Icons.person_remove_outlined,
                    color: Color(0xFFD96B6B),
                    size: 20,
                  ),
                  title: Text(
                    'Remove Contact',
                    style: GoogleFonts.josefinSans(
                      color: const Color(0xFFD96B6B),
                      fontWeight: FontWeight.w500,
                      fontSize: 14.5,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _QuickActionPill extends StatelessWidget {
  final IconData icon;
  final String label;
  final bool active;
  final VoidCallback onTap;

  const _QuickActionPill({
    required this.icon,
    required this.label,
    required this.onTap,
    this.active = false,
  });

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final accent = c.isDark ? kPendingBubbleColor : kPrimaryVariant;
    return Material(
      color: active ? accent.withValues(alpha: 0.14) : c.surface,
      borderRadius: BorderRadius.circular(14),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 11),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: active ? accent.withValues(alpha: 0.45) : c.border,
            ),
          ),
          child: Column(
            children: [
              Icon(
                icon,
                size: 19,
                color: active ? accent : c.textPrimary,
              ),
              const SizedBox(height: 4),
              Text(
                label,
                style: GoogleFonts.josefinSans(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: active ? accent : c.textPrimary,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
