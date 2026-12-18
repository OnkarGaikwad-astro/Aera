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
import 'package:aera/widgets/user_avatar.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';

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
  bool _readOnly = true;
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

  Future<void> _saveGroupName() async {
    final newName = _nameController.text.trim();
    if (newName.isEmpty) return;
    setState(() => _readOnly = true);
    FocusScope.of(context).unfocus();
    await SyncQueueService.instance.enqueueUpdateGroupName(
      chatId: widget.chatId,
      name: newName,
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

  Future<void> _exitGroup() async {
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
          'Exit Group',
          style: GoogleFonts.josefinSans(
            fontWeight: FontWeight.w600,
            color: c.textPrimary,
          ),
        ),
        content: Text(
          'Are you sure you want to leave this group?',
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
              'Exit',
              style: GoogleFonts.josefinSans(
                color: const Color(0xFFD96B6B),
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
    if (confirmed != true) return;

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

  Future<void> _messageMember(String targetUserId) async {
    HapticFeedback.heavyImpact();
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
        .map((m) => MessageParser.parseImageMessage(m['msg']?.toString() ?? ''))
        .whereType<ParsedImageMessage>()
        .toList()
        .reversed
        .toList();

    return Scaffold(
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
        padding: const EdgeInsets.all(14),
        children: [
          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: c.surface,
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: c.border),
            ),
            child: Column(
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
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(30),
                        child: Container(
                          color: c.inputBg,
                          height: 120,
                          width: 120,
                          child: _groupData.isNotEmpty
                              ? UserAvatar(
                                  imageUrl: picUrl,
                                  size: 120,
                                  borderRadius: 30,
                                )
                              : const Center(
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                  ),
                                ),
                        ),
                      ),
                    ),
                    Positioned(
                      right: 0,
                      bottom: 0,
                      child: GestureDetector(
                        onTap: _isUploading ? null : _changeProfilePic,
                        child: Container(
                          padding: const EdgeInsets.all(7),
                          decoration: BoxDecoration(
                            color: kPrimaryVariant,
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(color: c.surface, width: 2),
                          ),
                          child: _isUploading
                              ? const SizedBox(
                                  height: 14,
                                  width: 14,
                                  child: CircularProgressIndicator(
                                    color: Colors.white,
                                    strokeWidth: 1.5,
                                  ),
                                )
                              : const Icon(
                                  Icons.camera_alt_rounded,
                                  size: 16,
                                  color: Colors.white,
                                ),
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                GestureDetector(
                  onTap: () {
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
                      vertical: 6,
                    ),
                    decoration: BoxDecoration(
                      color: c.inputBg,
                      borderRadius: BorderRadius.circular(20),
                      border: Border.all(color: c.border),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          'Code: ${widget.chatId}',
                          style: GoogleFonts.spaceGrotesk(
                            fontSize: 12,
                            color: c.textSecondary,
                          ),
                        ),
                        const SizedBox(width: 6),
                        Icon(
                          Icons.copy_rounded,
                          size: 13,
                          color: c.textSecondary,
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 14),
                Row(
                  children: [
                    Expanded(
                      child: Container(
                        height: 48,
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(14),
                          color: c.inputBg,
                          border: Border.all(color: c.border),
                        ),
                        child: Center(
                          child: TextField(
                            controller: _nameController,
                            style: GoogleFonts.josefinSans(
                              fontSize: 17,
                              color: c.textPrimary,
                            ),
                            cursorColor: kAccent,
                            maxLines: 1,
                            readOnly: _readOnly,
                            decoration: InputDecoration(
                              isDense: true,
                              prefixIcon: IconButton(
                                onPressed: () {
                                  setState(() => _readOnly = !_readOnly);
                                },
                                icon: Icon(
                                  Icons.mode_edit_outline_outlined,
                                  color: c.textSecondary,
                                  size: 20,
                                ),
                              ),
                              border: InputBorder.none,
                            ),
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    ElevatedButton(
                      style: ElevatedButton.styleFrom(
                        elevation: 4,
                        backgroundColor: kPrimaryVariant,
                        minimumSize: const Size(48, 48),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                      ),
                      onPressed: _saveGroupName,
                      child: const Icon(
                        Icons.task_alt,
                        color: Color.fromARGB(255, 82, 255, 160),
                        size: 20,
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
          if (sharedImages.isNotEmpty) ...[
            const SizedBox(height: 14),
            Container(
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: c.border),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'SHARED MEDIA (${sharedImages.length})',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 11,
                      letterSpacing: 1.3,
                      color: c.textSecondary,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 10),
                  SizedBox(
                    height: 76,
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
                            child: CachedNetworkImage(
                              imageUrl: url,
                              width: 76,
                              height: 76,
                              fit: BoxFit.cover,
                            ),
                          ),
                        );
                      },
                    ),
                  ),
                ],
              ),
            ),
          ],
          const SizedBox(height: 14),
          Padding(
            padding: const EdgeInsets.only(left: 4, bottom: 8),
            child: Text(
              'GROUP MEMBERS (${_memberInfo.length})',
              style: GoogleFonts.spaceGrotesk(
                fontSize: 11,
                letterSpacing: 1.3,
                color: c.textSecondary,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          if (_memberInfo.isEmpty)
            Center(
              child: LottieBuilder.asset('assets/lotties/loader_cat.json'),
            )
          else
            Container(
              decoration: BoxDecoration(
                color: c.surface,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: c.border),
              ),
              child: ListView.separated(
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                itemCount: _memberInfo.length,
                separatorBuilder: (_, _) =>
                    Divider(height: 1, color: c.divider),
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
                        fontWeight: FontWeight.w600,
                        fontSize: 15,
                        color: c.textPrimary,
                      ),
                    ),
                    subtitle: Text(
                      uid,
                      overflow: TextOverflow.ellipsis,
                      style: GoogleFonts.spaceGrotesk(
                        color: c.textSecondary,
                        fontSize: 11,
                      ),
                    ),
                    trailing: isMe
                        ? null
                        : IconButton(
                            onPressed: () => _messageMember(uid),
                            icon: const Icon(
                              Icons.message_rounded,
                              color: kIcon,
                              size: 20,
                            ),
                          ),
                  );
                },
              ),
            ),
          const SizedBox(height: 16),
          SizedBox(
            width: double.infinity,
            child: OutlinedButton.icon(
              style: OutlinedButton.styleFrom(
                side: const BorderSide(color: Color(0xFFD96B6B)),
                backgroundColor: c.surface,
                padding: const EdgeInsets.symmetric(vertical: 12),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(14),
                ),
              ),
              onPressed: _exitGroup,
              icon: const Icon(
                Icons.exit_to_app_rounded,
                color: Color(0xFFD96B6B),
                size: 19,
              ),
              label: Text(
                'Exit Group',
                style: GoogleFonts.josefinSans(
                  fontWeight: FontWeight.w600,
                  color: const Color(0xFFD96B6B),
                ),
              ),
            ),
          ),
          const SizedBox(height: 20),
        ],
      ),
    );
  }
}
