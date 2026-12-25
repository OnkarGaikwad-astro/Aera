import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/screens/chat/chat_page.dart';
import 'package:aera/widgets/loading_dialog.dart';
import 'package:aera/widgets/people_skeleton_list.dart';
import 'package:aera/widgets/cached_chat_image.dart';
import 'package:aera/widgets/common/wallpaper_picker_sheet.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class GroupInfoPage extends StatefulWidget {
  final String chatId;

  const GroupInfoPage({super.key, required this.chatId});

  @override
  State<GroupInfoPage> createState() => _GroupInfoPageState();
}

class _GroupInfoPageState extends State<GroupInfoPage> {
  final TextEditingController _nameController = TextEditingController();

  List<Map<String, dynamic>> _groupData = [];
  List<Map<String, dynamic>> _memberInfo = [];
  bool _isUploading = false;

  @override
  void initState() {
    super.initState();
    _loadData();
  }

  @override
  void dispose() {
    _nameController.dispose();
    super.dispose();
  }

  Future<void> _loadData() async {
    final data = await chatApi.getGroupMembers(widget.chatId);
    if (!mounted) return;
    setState(() {
      _groupData = data;
      if (data.isNotEmpty) {
        _nameController.text = data[0]['name']?.toString() ?? '';
      }
    });

    if (data.isNotEmpty && data[0]['members'] is List) {
      final members = await chatApi.getUsersByIds(data[0]['members'] as List);
      if (mounted) {
        setState(() => _memberInfo = members);
      }
    }
  }

  Future<void> _refreshContacts() async {
    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    final contacts = await chatApi.getUserContacts(email);
    AppState.instance.updateContacts(contacts);
  }

  Future<void> _changeProfilePic() async {
    HapticFeedback.selectionClick();
    final image = await MediaService.instance.pickImageFromGallery();
    if (image == null) return;

    setState(() => _isUploading = true);
    try {
      final url = await MediaService.instance.uploadImageFile(image);
      await chatApi.updateGroupProfilePic(widget.chatId, url);
      await _loadData();
      await _refreshContacts();
    } finally {
      if (mounted) setState(() => _isUploading = false);
    }
  }

  Future<void> _saveGroupName(String newName) async {
    final trimmed = newName.trim();
    if (trimmed.isEmpty) return;
    _nameController.text = trimmed;
    if (_groupData.isNotEmpty) {
      setState(() => _groupData[0]['name'] = trimmed);
    }
    await SyncQueueService.instance.enqueueUpdateGroupName(
      chatId: widget.chatId,
      name: trimmed,
    );
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Group name updated'),
          duration: Duration(seconds: 1),
        ),
      );
    }
  }

  void _openRenameSheet(String currentName) {
    final c = AppThemeColors.of(context);
    _nameController.text = currentName;

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: c.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(22)),
      ),
      builder: (sheetCtx) => Padding(
        padding: EdgeInsets.fromLTRB(
          20,
          14,
          20,
          MediaQuery.of(sheetCtx).viewInsets.bottom + 24,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Center(
              child: Container(
                width: 38,
                height: 4,
                decoration: BoxDecoration(
                  color: c.border,
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              'Rename Group',
              style: GoogleFonts.josefinSans(
                fontSize: 18,
                fontWeight: FontWeight.w600,
                color: c.textPrimary,
              ),
            ),
            const SizedBox(height: 14),
            TextField(
              controller: _nameController,
              autofocus: true,
              textCapitalization: TextCapitalization.words,
              cursorColor: c.textPrimary,
              style: GoogleFonts.josefinSans(color: c.textPrimary),
              decoration: InputDecoration(
                labelText: 'Group Name',
                labelStyle: GoogleFonts.josefinSans(
                  color: c.textSecondary,
                  fontSize: 13,
                ),
                filled: true,
                fillColor: c.inputBg,
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(14),
                  borderSide: BorderSide(color: c.border),
                ),
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(14),
                  borderSide: const BorderSide(
                    color: kPrimaryVariant,
                    width: 1.4,
                  ),
                ),
              ),
            ),
            const SizedBox(height: 16),
            SizedBox(
              height: 48,
              child: ElevatedButton(
                onPressed: () {
                  Navigator.pop(sheetCtx);
                  _saveGroupName(_nameController.text);
                },
                style: ElevatedButton.styleFrom(
                  backgroundColor: kPrimaryVariant,
                  foregroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
                child: Text(
                  'Save Name',
                  style: GoogleFonts.josefinSans(
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Future<void> _clearChat() async {
    final confirmed = await _confirm(
      title: 'Clear Chat',
      message: 'Remove all group messages on this device?',
      confirmLabel: 'Clear',
    );
    if (!confirmed) return;
    await SyncQueueService.instance.enqueueClearChat(chatId: widget.chatId);
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Group chat cleared')),
      );
    }
  }

  Future<void> _exitGroup() async {
    final confirmed = await _confirm(
      title: 'Exit Group',
      message: 'Are you sure you want to leave this group?',
      confirmLabel: 'Exit',
    );
    if (!confirmed) return;

    final email = AuthService.instance.currentEmail;
    if (email == null) return;
    await SyncQueueService.instance.enqueueLeaveGroup(
      myEmail: email,
      chatId: widget.chatId,
    );
    if (!mounted) return;
    Navigator.pop(context); // close GroupInfoPage
    Navigator.pop(context); // close GroupChatPage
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

  Future<void> _messageMember(String targetUserId) async {
    HapticFeedback.selectionClick();
    final me = AuthService.instance.currentEmail;
    if (me == null) return;

    showLoadingDialog(context, 'Opening chat…');
    try {
      await chatApi.addContact(me, targetUserId);
      await _refreshContacts();
    } finally {
      if (mounted) {
        Navigator.pop(context);
        Navigator.push(
          context,
          MaterialPageRoute(
            builder: (_) => ChatPage(contactId: targetUserId),
          ),
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final myEmail = AuthService.instance.currentEmail;
    final picUrl = _groupData.isNotEmpty
        ? (_groupData[0]['profile_pic']?.toString() ??
              AppConstants.defaultAvatarUrl)
        : '';
    final groupName = _groupData.isNotEmpty
        ? (_groupData[0]['name']?.toString() ?? 'Group')
        : 'Group';

    final sharedImages = AppState.instance
        .getChatMessages(widget.chatId)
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
          'Group Info',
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
          // Group Hero Header
          Column(
            children: [
              Stack(
                children: [
                  GestureDetector(
                    onTap: picUrl.isNotEmpty
                        ? () => showProfileImageDialog(
                              context,
                              imageUrl: picUrl,
                              name: groupName,
                              subtitle: 'Group Code: ${widget.chatId}',
                            )
                        : null,
                    child: Container(
                      height: 104,
                      width: 104,
                      decoration: BoxDecoration(
                        color: c.surface,
                        borderRadius: BorderRadius.circular(28),
                      ),
                      child: _groupData.isNotEmpty
                          ? UserAvatar(
                              imageUrl: picUrl,
                              size: 104,
                              borderRadius: 28,
                            )
                          : const Center(
                              child: CircularProgressIndicator(
                                strokeWidth: 2,
                                color: kPrimaryVariant,
                              ),
                            ),
                    ),
                  ),
                  Positioned(
                    right: -2,
                    bottom: -2,
                    child: GestureDetector(
                      onTap: _isUploading ? null : _changeProfilePic,
                      child: Container(
                        padding: const EdgeInsets.all(6),
                        decoration: BoxDecoration(
                          color: kPrimaryVariant,
                          borderRadius: BorderRadius.circular(11),
                          border: Border.all(
                            color: c.isDark
                                ? kBackground
                                : const Color(0xFFEEF3FA),
                            width: 2,
                          ),
                        ),
                        child: _isUploading
                            ? const SizedBox(
                                height: 13,
                                width: 13,
                                child: CircularProgressIndicator(
                                  color: Colors.white,
                                  strokeWidth: 1.6,
                                ),
                              )
                            : const Icon(
                                Icons.camera_alt_rounded,
                                size: 14,
                                color: Colors.white,
                              ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 14),
              Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Flexible(
                    child: Text(
                      groupName,
                      textAlign: TextAlign.center,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.josefinSans(
                        fontSize: 22,
                        fontWeight: FontWeight.w600,
                        color: c.textPrimary,
                      ),
                    ),
                  ),
                  const SizedBox(width: 6),
                  GestureDetector(
                    onTap: () => _openRenameSheet(groupName),
                    child: Icon(
                      Icons.edit_outlined,
                      size: 18,
                      color: c.textSecondary,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              GestureDetector(
                onTap: () {
                  HapticFeedback.selectionClick();
                  Clipboard.setData(ClipboardData(text: widget.chatId));
                  ScaffoldMessenger.of(context).showSnackBar(
                    const SnackBar(
                      content: Text('Group code copied'),
                      duration: Duration(seconds: 1),
                    ),
                  );
                },
                child: Container(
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
                      Text(
                        'Code: ${widget.chatId}',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 11.5,
                          color: c.textSecondary,
                        ),
                      ),
                      const SizedBox(width: 6),
                      Icon(
                        Icons.copy_rounded,
                        size: 12,
                        color: c.textSecondary,
                      ),
                    ],
                  ),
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
                  final isMuted = mutedIds.contains(widget.chatId);
                  final isPinned = pinnedIds.contains(widget.chatId);
                  return Row(
                    children: [
                      Expanded(
                        child: _GroupActionPill(
                          icon: Icons.chat_bubble_outline_rounded,
                          label: 'Chat',
                          onTap: () => Navigator.pop(context),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: _GroupActionPill(
                          icon: isMuted
                              ? Icons.notifications_active_outlined
                              : Icons.notifications_off_outlined,
                          label: isMuted ? 'Unmute' : 'Mute',
                          active: isMuted,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            AppState.instance.toggleMuteChat(widget.chatId);
                          },
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: _GroupActionPill(
                          icon: isPinned
                              ? Icons.push_pin_rounded
                              : Icons.push_pin_outlined,
                          label: isPinned ? 'Unpin' : 'Pin',
                          active: isPinned,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            AppState.instance.togglePinChat(widget.chatId);
                          },
                        ),
                      ),
                    ],
                  );
                },
              );
            },
          ),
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
          const SizedBox(height: 20),
          Padding(
            padding: const EdgeInsets.only(left: 10, bottom: 7),
            child: Text(
              'Members (${_memberInfo.length})',
              style: GoogleFonts.josefinSans(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: c.isDark ? c.textSecondary : kPrimaryVariant,
              ),
            ),
          ),
          if (_memberInfo.isEmpty)
            const PeopleSkeletonList(itemCount: 3)
          else
            Material(
              color: c.surface,
              borderRadius: BorderRadius.circular(16),
              clipBehavior: Clip.antiAlias,
              child: ListView.separated(
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                itemCount: _memberInfo.length,
                separatorBuilder: (_, _) => Divider(
                  height: 1,
                  thickness: 0.7,
                  indent: 68,
                  color: c.divider,
                ),
                itemBuilder: (_, index) {
                  final member = _memberInfo[index];
                  final uid = member['user_id']?.toString() ?? '';
                  final name = member['name']?.toString() ?? 'User';
                  final pic = member['profile_pic']?.toString() ??
                      AppConstants.defaultAvatarUrl;
                  final isMe = uid == myEmail;

                  return ListTile(
                    leading: Hero(
                      tag: uid,
                      child: UserAvatar(
                        imageUrl: pic,
                        size: 42,
                        borderRadius: 12,
                      ),
                    ),
                    title: Text(
                      isMe ? '$name (You)' : name,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.josefinSans(
                        fontWeight: FontWeight.w500,
                        fontSize: 15,
                        color: c.textPrimary,
                      ),
                    ),
                    subtitle: Text(
                      uid,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.spaceGrotesk(
                        color: c.textSecondary,
                        fontSize: 11.5,
                      ),
                    ),
                    trailing: isMe
                        ? null
                        : IconButton(
                            onPressed: () => _messageMember(uid),
                            icon: Icon(
                              Icons.chat_bubble_outline_rounded,
                              color: c.isDark
                                  ? kPendingBubbleColor
                                  : kPrimaryVariant,
                              size: 19,
                            ),
                          ),
                  );
                },
              ),
            ),
          const SizedBox(height: 20),
          Material(
            color: c.surface,
            borderRadius: BorderRadius.circular(16),
            clipBehavior: Clip.antiAlias,
            child: Column(
              children: [
                ListTile(
                  onTap: () => showWallpaperPickerSheet(
                    context,
                    title: 'Group Wallpaper',
                    currentValue: AppState.instance
                        .getEffectiveChatBackground(widget.chatId),
                    onSelected: (val) => AppState.instance
                        .setChatBackground(widget.chatId, val),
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
                  onTap: _clearChat,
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
                  onTap: _exitGroup,
                  leading: const Icon(
                    Icons.exit_to_app_rounded,
                    color: Color(0xFFD96B6B),
                    size: 20,
                  ),
                  title: Text(
                    'Exit Group',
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

class _GroupActionPill extends StatelessWidget {
  final IconData icon;
  final String label;
  final bool active;
  final VoidCallback onTap;

  const _GroupActionPill({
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
