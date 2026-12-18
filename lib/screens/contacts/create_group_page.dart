import 'dart:async';
import 'dart:math';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/widgets/loading_dialog.dart';
import 'package:aera/widgets/people_skeleton_list.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';

class CreateGroupPage extends StatefulWidget {
  const CreateGroupPage({super.key});

  @override
  State<CreateGroupPage> createState() => _CreateGroupPageState();
}

class _CreateGroupPageState extends State<CreateGroupPage> {
  final TextEditingController _searchController = TextEditingController();
  final TextEditingController _groupNameController = TextEditingController();

  Map<String, dynamic> _result = {'count': null, 'users': <dynamic>[]};
  final Set<String> _selectedUsers = {};
  final Map<String, String> _selectedNames = {};
  Timer? _searchDebounce;
  bool _isUploading = false;
  String _imgUrl = '';

  @override
  void initState() {
    super.initState();
    _fetchAllUsers();
  }

  @override
  void dispose() {
    _searchDebounce?.cancel();
    _searchController.dispose();
    _groupNameController.dispose();
    super.dispose();
  }

  List<dynamic> _filterOutSelf(List<dynamic> users) {
    final myEmail = AuthService.instance.currentEmail;
    if (myEmail == null) return users;
    return users
        .where((u) => u is Map && u['user_id']?.toString() != myEmail)
        .toList();
  }

  Future<void> _fetchAllUsers() async {
    final data = await chatApi.getAllUsers();
    final filtered = _filterOutSelf((data['users'] as List?) ?? []);
    if (!mounted) return;
    setState(() {
      _result = {'count': filtered.length, 'users': filtered};
    });
  }

  void _onSearchChanged(String query) {
    setState(() {});
    _searchDebounce?.cancel();
    _searchDebounce = Timer(const Duration(milliseconds: 250), () {
      if (!mounted) return;
      if (query.trim().isEmpty) {
        _fetchAllUsers();
      } else {
        _filterList(query);
      }
    });
  }

  Future<void> _filterList(String query) async {
    final users = await chatApi.searchUsers(query.toLowerCase().trim());
    final filtered = _filterOutSelf(users);
    if (!mounted) return;
    setState(() {
      _result = {'count': filtered.length, 'users': filtered};
    });
  }

  String _generateGroupId({int length = 8}) {
    const chars = 'abcdefghijklmnopqrstuvwxyz0123456789';
    final random = Random.secure();
    return List.generate(
      length,
      (_) => chars[random.nextInt(chars.length)],
    ).join();
  }

  Future<void> _pickAndUploadImage() async {
    HapticFeedback.selectionClick();
    final image = await MediaService.instance.pickImageFromGallery();
    if (image == null) return;

    setState(() => _isUploading = true);
    try {
      final url = await MediaService.instance.uploadImageFile(image);
      if (mounted) setState(() => _imgUrl = url);
    } finally {
      if (mounted) setState(() => _isUploading = false);
    }
  }

  Future<void> _createGroup() async {
    HapticFeedback.mediumImpact();
    final name = _groupNameController.text.trim();
    if (name.isEmpty || _selectedUsers.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'Please enter a group name and select at least one member.',
          ),
        ),
      );
      return;
    }

    final avatarUrl =
        _imgUrl.isNotEmpty ? _imgUrl : AppConstants.defaultAvatarUrl;
    final chatId = _generateGroupId();

    showLoadingDialog(context, 'Creating group…');
    try {
      await chatApi.createGroup(
        _selectedUsers.toList(),
        name,
        avatarUrl,
        chatId,
      );
      final email = AuthService.instance.currentEmail;
      if (email != null) {
        final contacts = await chatApi.getUserContacts(email);
        AppState.instance.updateContacts(contacts);
      }
    } finally {
      if (mounted) {
        Navigator.pop(context); // close loading dialog
        Navigator.pop(context); // close CreateGroupPage
      }
    }
  }

  void _toggleUser(String uid, String name) {
    HapticFeedback.selectionClick();
    setState(() {
      if (_selectedUsers.contains(uid)) {
        _selectedUsers.remove(uid);
        _selectedNames.remove(uid);
      } else {
        _selectedUsers.add(uid);
        _selectedNames[uid] = name;
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final count = _result['count'] as int?;
    final users = (_result['users'] as List?) ?? [];

    return GestureDetector(
      onTap: () => FocusScope.of(context).unfocus(),
      child: Scaffold(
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
            'Create Group',
            style: GoogleFonts.josefinSans(
              fontSize: 18,
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
        bottomNavigationBar: SafeArea(
          child: Container(
            padding: const EdgeInsets.fromLTRB(16, 10, 16, 14),
            decoration: BoxDecoration(
              color: c.surface,
              border: Border(top: BorderSide(color: c.divider)),
            ),
            child: SizedBox(
              height: 50,
              child: ElevatedButton(
                onPressed: _createGroup,
                style: ElevatedButton.styleFrom(
                  backgroundColor: kPrimaryVariant,
                  foregroundColor: Colors.white,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                ),
                child: Text(
                  _selectedUsers.isEmpty
                      ? 'Create Group'
                      : 'Create Group (${_selectedUsers.length})',
                  style: GoogleFonts.josefinSans(
                    fontSize: 15.5,
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
                  ),
                ),
              ),
            ),
          ),
        ),
        body: RefreshIndicator(
          color: kPrimaryVariant,
          onRefresh: () async {
            final q = _searchController.text.trim();
            if (q.isEmpty) {
              await _fetchAllUsers();
            } else {
              await _filterList(q);
            }
          },
          child: ListView(
            physics: const BouncingScrollPhysics(
              parent: AlwaysScrollableScrollPhysics(),
            ),
            padding: const EdgeInsets.fromLTRB(14, 16, 14, 24),
            children: [
              // Group Avatar + Name Card
              Container(
                padding: const EdgeInsets.all(14),
                decoration: BoxDecoration(
                  color: c.surface,
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: c.border),
                ),
                child: Row(
                  children: [
                    GestureDetector(
                      onTap: _isUploading ? null : _pickAndUploadImage,
                      child: Stack(
                        children: [
                          Container(
                            width: 62,
                            height: 62,
                            decoration: BoxDecoration(
                              color: c.inputBg,
                              borderRadius: BorderRadius.circular(18),
                              border: Border.all(color: c.border),
                            ),
                            child: _isUploading
                                ? const Center(
                                    child: SizedBox(
                                      width: 22,
                                      height: 22,
                                      child: CircularProgressIndicator(
                                        strokeWidth: 2,
                                        color: kPrimaryVariant,
                                      ),
                                    ),
                                  )
                                : _imgUrl.isEmpty
                                    ? Icon(
                                        Icons.group_rounded,
                                        color: c.textSecondary,
                                        size: 28,
                                      )
                                    : UserAvatar(
                                        imageUrl: _imgUrl,
                                        size: 62,
                                        borderRadius: 18,
                                      ),
                          ),
                          Positioned(
                            right: -2,
                            bottom: -2,
                            child: Container(
                              padding: const EdgeInsets.all(4),
                              decoration: BoxDecoration(
                                color: kPrimaryVariant,
                                borderRadius: BorderRadius.circular(8),
                                border: Border.all(
                                  color: c.surface,
                                  width: 1.5,
                                ),
                              ),
                              child: const Icon(
                                Icons.camera_alt_rounded,
                                size: 12,
                                color: Colors.white,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(width: 14),
                    Expanded(
                      child: TextField(
                        controller: _groupNameController,
                        textCapitalization: TextCapitalization.words,
                        cursorColor: c.textPrimary,
                        style: GoogleFonts.josefinSans(
                          color: c.textPrimary,
                          fontSize: 15.5,
                        ),
                        decoration: InputDecoration(
                          labelText: 'Group Name',
                          labelStyle: GoogleFonts.josefinSans(
                            color: c.textSecondary,
                            fontSize: 13.5,
                          ),
                          hintText: 'e.g. Weekend Plans',
                          hintStyle: GoogleFonts.josefinSans(color: kTextHint),
                          fillColor: c.inputBg,
                          filled: true,
                          contentPadding: const EdgeInsets.symmetric(
                            horizontal: 14,
                            vertical: 14,
                          ),
                          enabledBorder: OutlineInputBorder(
                            borderSide: BorderSide(color: c.border),
                            borderRadius: BorderRadius.circular(14),
                          ),
                          focusedBorder: OutlineInputBorder(
                            borderSide: const BorderSide(
                              color: kPrimaryVariant,
                              width: 1.4,
                            ),
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              if (_selectedUsers.isNotEmpty) ...[
                const SizedBox(height: 14),
                SizedBox(
                  height: 36,
                  child: ListView.separated(
                    scrollDirection: Axis.horizontal,
                    itemCount: _selectedUsers.length,
                    separatorBuilder: (_, __) => const SizedBox(width: 8),
                    itemBuilder: (_, idx) {
                      final uid = _selectedUsers.elementAt(idx);
                      final label = _selectedNames[uid] ?? uid;
                      return InputChip(
                        backgroundColor: kPrimaryVariant,
                        deleteIconColor: Colors.white70,
                        side: BorderSide.none,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(18),
                        ),
                        label: Text(
                          label,
                          style: GoogleFonts.josefinSans(
                            color: Colors.white,
                            fontSize: 12.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                        onDeleted: () => _toggleUser(uid, label),
                      );
                    },
                  ),
                ),
              ],
              const SizedBox(height: 14),
              TextField(
                controller: _searchController,
                onChanged: _onSearchChanged,
                cursorColor: c.textPrimary,
                style: GoogleFonts.josefinSans(
                  color: c.textPrimary,
                  fontSize: 15,
                ),
                decoration: InputDecoration(
                  prefixIcon: Icon(
                    Icons.search_rounded,
                    size: 21,
                    color: c.textSecondary,
                  ),
                  suffixIcon: _searchController.text.isNotEmpty
                      ? IconButton(
                          icon: Icon(
                            Icons.close_rounded,
                            size: 18,
                            color: c.textSecondary,
                          ),
                          onPressed: () {
                            _searchController.clear();
                            setState(() {});
                            _fetchAllUsers();
                          },
                        )
                      : null,
                  hintText: 'Search people to add',
                  hintStyle: GoogleFonts.josefinSans(
                    color: c.textSecondary,
                    fontSize: 14,
                  ),
                  contentPadding: const EdgeInsets.symmetric(vertical: 14),
                  fillColor: c.surface,
                  filled: true,
                  enabledBorder: OutlineInputBorder(
                    borderSide: BorderSide(color: c.border),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  focusedBorder: OutlineInputBorder(
                    borderSide: const BorderSide(
                      color: kPrimaryVariant,
                      width: 1.4,
                    ),
                    borderRadius: BorderRadius.circular(16),
                  ),
                ),
              ),
              const SizedBox(height: 18),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      'Select Members',
                      style: GoogleFonts.josefinSans(
                        fontSize: 13.5,
                        fontWeight: FontWeight.w600,
                        color: c.isDark ? c.textSecondary : kPrimaryVariant,
                      ),
                    ),
                    if (_selectedUsers.isNotEmpty)
                      Text(
                        '${_selectedUsers.length} selected',
                        style: GoogleFonts.spaceGrotesk(
                          fontSize: 12,
                          color: c.textSecondary,
                        ),
                      ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              AnimatedSwitcher(
                duration: const Duration(milliseconds: 220),
                switchInCurve: Curves.easeOutCubic,
                child: count == null
                    ? const PeopleSkeletonList(
                        key: ValueKey('cg_loading'),
                        circularTrailing: true,
                      )
                    : count == 0
                        ? Column(
                            key: const ValueKey('cg_empty'),
                            children: [
                              const SizedBox(height: 80),
                              Center(
                                child: Icon(
                                  Icons.person_search_outlined,
                                  size: 46,
                                  color: c.textSecondary.withValues(alpha: 0.75),
                                ),
                              ),
                              const SizedBox(height: 12),
                              Text(
                                'No users found',
                                textAlign: TextAlign.center,
                                style: GoogleFonts.josefinSans(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w500,
                                  color: c.textPrimary,
                                ),
                              ),
                            ],
                          )
                        : Material(
                            key: const ValueKey('cg_list'),
                            color: c.surface,
                            borderRadius: BorderRadius.circular(16),
                            clipBehavior: Clip.antiAlias,
                            child: ListView.separated(
                              shrinkWrap: true,
                              physics: const NeverScrollableScrollPhysics(),
                              itemCount: users.length,
                              separatorBuilder: (_, __) => Divider(
                                height: 1,
                                thickness: 0.7,
                                indent: 72,
                                color: c.divider,
                              ),
                              itemBuilder: (_, index) {
                                final user = Map<String, dynamic>.from(
                                  users[index] as Map,
                                );
                                final uid = user['user_id']?.toString() ?? '';
                                final name = user['name']?.toString() ?? 'User';
                                final pic = user['profile_pic']?.toString() ??
                                    AppConstants.defaultAvatarUrl;
                                final isSelected = _selectedUsers.contains(uid);

                                return InkWell(
                                  onTap: () => _toggleUser(uid, name),
                                  splashColor:
                                      kPrimaryVariant.withValues(alpha: 0.12),
                                  child: Padding(
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 14,
                                      vertical: 11,
                                    ),
                                    child: Row(
                                      children: [
                                        UserAvatar(
                                          imageUrl: pic,
                                          size: 46,
                                          borderRadius: 14,
                                        ),
                                        const SizedBox(width: 12),
                                        Expanded(
                                          child: Column(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.start,
                                            children: [
                                              Text(
                                                name,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                style: GoogleFonts.josefinSans(
                                                  fontWeight: FontWeight.w500,
                                                  fontSize: 15,
                                                  color: c.textPrimary,
                                                ),
                                              ),
                                              const SizedBox(height: 2),
                                              Text(
                                                uid,
                                                maxLines: 1,
                                                overflow: TextOverflow.ellipsis,
                                                style: GoogleFonts.josefinSans(
                                                  color: c.textSecondary,
                                                  fontSize: 12.5,
                                                ),
                                              ),
                                            ],
                                          ),
                                        ),
                                        const SizedBox(width: 10),
                                        AnimatedContainer(
                                          duration:
                                              const Duration(milliseconds: 160),
                                          width: 24,
                                          height: 24,
                                          decoration: BoxDecoration(
                                            shape: BoxShape.circle,
                                            color: isSelected
                                                ? kPrimaryVariant
                                                : Colors.transparent,
                                            border: Border.all(
                                              color: isSelected
                                                  ? kPrimaryVariant
                                                  : c.border,
                                              width: 1.6,
                                            ),
                                          ),
                                          child: isSelected
                                              ? const Icon(
                                                  Icons.check_rounded,
                                                  size: 15,
                                                  color: Colors.white,
                                                )
                                              : null,
                                        ),
                                      ],
                                    ),
                                  ),
                                );
                              },
                            ),
                          ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
