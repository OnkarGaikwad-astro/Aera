import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/core/services/sync_queue_service.dart';
import 'package:aera/core/utils/message_parser.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:cached_network_image/cached_network_image.dart';
import 'package:flutter/material.dart';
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
          'Contact Info',
          style: GoogleFonts.josefinSans(
            fontSize: 18,
            fontWeight: FontWeight.w500,
          ),
        ),
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: c.surface,
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: c.border),
            ),
            child: Column(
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
                      size: 110,
                      borderRadius: 28,
                    ),
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  name,
                  textAlign: TextAlign.center,
                  style: GoogleFonts.josefinSans(
                    fontSize: 22,
                    fontWeight: FontWeight.w600,
                    color: c.textPrimary,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  widget.contactId,
                  style: GoogleFonts.spaceGrotesk(
                    fontSize: 12,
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
                    color: c.inputBg,
                    borderRadius: BorderRadius.circular(20),
                    border: Border.all(color: c.border),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        Icons.circle,
                        size: 9,
                        color: _isOnline
                            ? const Color(0xFFAEEED3)
                            : c.textSecondary,
                      ),
                      const SizedBox(width: 6),
                      Text(
                        _isOnline
                            ? 'Online'
                            : (_lastSeen != null && _lastSeen!.isNotEmpty
                                  ? 'Last seen: ${_lastSeen!.replaceAll('\n', ' ')}'
                                  : 'Offline'),
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 11,
                          color: c.textSecondary,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
          if (bio.isNotEmpty) ...[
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
                    'BIO',
                    style: GoogleFonts.spaceGrotesk(
                      fontSize: 11,
                      letterSpacing: 1.3,
                      color: c.textSecondary,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    bio,
                    style: GoogleFonts.josefinSans(
                      fontSize: 14,
                      color: c.textPrimary,
                    ),
                  ),
                ],
              ),
            ),
          ],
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
          Container(
            decoration: BoxDecoration(
              color: c.surface,
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: c.border),
            ),
            child: Column(
              children: [
                ListTile(
                  onTap: () => _clearChat(chatId),
                  leading: Icon(
                    Icons.cleaning_services_outlined,
                    color: c.textSecondary,
                  ),
                  title: Text(
                    'Clear Chat',
                    style: GoogleFonts.josefinSans(color: c.textPrimary),
                  ),
                ),
                Divider(height: 1, color: c.divider),
                ListTile(
                  onTap: _removeContact,
                  leading: const Icon(
                    Icons.person_remove_outlined,
                    color: Color(0xFFD96B6B),
                  ),
                  title: Text(
                    'Remove Contact',
                    style: GoogleFonts.josefinSans(
                      color: const Color(0xFFD96B6B),
                      fontWeight: FontWeight.w600,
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
