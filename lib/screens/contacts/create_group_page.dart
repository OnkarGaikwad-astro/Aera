import 'dart:math';

import 'package:aera/core/constants/app_colors.dart';
import 'package:aera/core/constants/app_constants.dart';
import 'package:aera/core/services/app_state.dart';
import 'package:aera/core/services/auth_service.dart';
import 'package:aera/core/services/media_service.dart';
import 'package:aera/core/services/supabase_chat_api.dart';
import 'package:aera/widgets/loading_dialog.dart';
import 'package:aera/widgets/user_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:lottie/lottie.dart';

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
  bool _isUploading = false;
  String _imgUrl = '';

  @override
  void initState() {
    super.initState();
    _fetchAllUsers();
  }

  @override
  void dispose() {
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
    HapticFeedback.heavyImpact();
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
    HapticFeedback.heavyImpact();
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

    showLoadingDialog(context, 'Creating Group...');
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

  @override
  Widget build(BuildContext context) {
    final c = AppThemeColors.of(context);
    final count = _result['count'] as int?;
    final users = (_result['users'] as List?) ?? [];

    return Scaffold(
      appBar: AppBar(
        backgroundColor: c.appBar,
        leading: IconButton(
          onPressed: () => Navigator.pop(context),
          icon: const Icon(Icons.arrow_back_ios_new_rounded),
        ),
        centerTitle: true,
        title: Text(
          'Create Group',
          style: GoogleFonts.josefinSans(letterSpacing: 2),
        ),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.only(top: 10, bottom: 20),
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              child: Container(
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(15),
                  color: c.surface,
                  border: Border.all(color: c.border),
                ),
                height: 70,
                padding: const EdgeInsets.symmetric(horizontal: 8),
                child: Row(
                  children: [
                    Material(
                      color: kPrimaryVariant,
                      borderRadius: BorderRadius.circular(14),
                      child: InkWell(
                        borderRadius: BorderRadius.circular(14),
                        onTap: _pickAndUploadImage,
                        child: SizedBox(
                          height: 50,
                          width: 50,
                          child: _imgUrl.isEmpty
                              ? const Icon(
                                  Icons.wallpaper_rounded,
                                  color: Colors.white,
                                )
                              : UserAvatar(
                                  imageUrl: _imgUrl,
                                  size: 50,
                                  borderRadius: 12,
                                ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: SizedBox(
                        height: 50,
                        child: TextField(
                          controller: _groupNameController,
                          cursorColor: kAccent,
                          style: GoogleFonts.josefinSans(color: c.textPrimary),
                          decoration: InputDecoration(
                            prefixIcon: Icon(
                              Icons.double_arrow_rounded,
                              size: 22,
                              color: c.textSecondary,
                            ),
                            hintText: 'Enter Group Name...',
                            hintStyle: GoogleFonts.josefinSans(
                              letterSpacing: 1.4,
                              color: c.textSecondary,
                            ),
                            fillColor: c.inputBg,
                            filled: true,
                            enabledBorder: OutlineInputBorder(
                              borderSide: BorderSide(color: c.border),
                              borderRadius: BorderRadius.circular(14),
                            ),
                            focusedBorder: OutlineInputBorder(
                              borderSide:
                                  const BorderSide(color: kPrimaryVariant),
                              borderRadius: BorderRadius.circular(14),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
              child: Row(
                children: [
                  Expanded(
                    child: Material(
                      borderRadius: BorderRadius.circular(15),
                      color: c.surface,
                      child: InkWell(
                        borderRadius: BorderRadius.circular(15),
                        onTap: _pickAndUploadImage,
                        child: Container(
                          height: 50,
                          decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(15),
                            border: Border.all(color: c.border),
                          ),
                          child: Row(
                            children: [
                              Padding(
                                padding: const EdgeInsets.all(6.0),
                                child: Container(
                                  height: 38,
                                  width: 38,
                                  decoration: BoxDecoration(
                                    borderRadius: BorderRadius.circular(12),
                                    color: kPrimaryVariant,
                                  ),
                                  child: _isUploading
                                      ? const Padding(
                                          padding: EdgeInsets.all(9),
                                          child: CircularProgressIndicator(
                                            strokeWidth: 2,
                                            color: Colors.white,
                                          ),
                                        )
                                      : const Icon(
                                          Icons.file_upload_outlined,
                                          color: Colors.white,
                                          size: 20,
                                        ),
                                ),
                              ),
                              Expanded(
                                child: Padding(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 6,
                                  ),
                                  child: Text(
                                    _imgUrl.isEmpty
                                        ? 'Upload Group Image'
                                        : 'Change Image',
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      fontSize: 14,
                                      color: c.textPrimary,
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Material(
                    borderRadius: BorderRadius.circular(15),
                    color: kPrimaryVariant,
                    child: InkWell(
                      borderRadius: BorderRadius.circular(15),
                      onTap: _createGroup,
                      child: SizedBox(
                        height: 50,
                        child: Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 14),
                          child: Row(
                            children: [
                              const Icon(
                                Icons.task_alt,
                                color: Color.fromARGB(255, 83, 247, 88),
                                size: 20,
                              ),
                              const SizedBox(width: 8),
                              Text(
                                _selectedUsers.isEmpty
                                    ? 'Done'
                                    : 'Done (${_selectedUsers.length})',
                                style: GoogleFonts.josefinSans(
                                  fontSize: 15,
                                  fontWeight: FontWeight.w600,
                                  color: Colors.white,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10),
              child: SizedBox(
                height: 50,
                child: TextField(
                  controller: _searchController,
                  onChanged: _filterList,
                  cursorColor: kAccent,
                  style: GoogleFonts.josefinSans(color: c.textPrimary),
                  decoration: InputDecoration(
                    prefixIcon: const Icon(Icons.search, size: 22),
                    hintText: 'Search among the stars.....',
                    hintStyle: GoogleFonts.josefinSans(
                      letterSpacing: 1.4,
                      color: c.textSecondary,
                    ),
                    fillColor: c.searchFill,
                    filled: true,
                    enabledBorder: OutlineInputBorder(
                      borderSide: BorderSide(color: c.border),
                      borderRadius: BorderRadius.circular(18),
                    ),
                    focusedBorder: OutlineInputBorder(
                      borderSide: const BorderSide(color: kPrimaryVariant),
                      borderRadius: BorderRadius.circular(18),
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(height: 10),
            if (count == null) ...[
              const SizedBox(height: 100),
              LottieBuilder.asset('assets/lotties/hello.json'),
            ] else if (count == 0) ...[
              const SizedBox(height: 140),
              LottieBuilder.asset('assets/lotties/loader_cat.json'),
            ] else
              ListView.builder(
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                itemCount: users.length,
                itemBuilder: (_, index) {
                  final user = Map<String, dynamic>.from(users[index] as Map);
                  final uid = user['user_id']?.toString() ?? '';
                  final name = user['name']?.toString() ?? 'User';
                  final pic = user['profile_pic']?.toString() ??
                      AppConstants.defaultAvatarUrl;
                  final isSelected = _selectedUsers.contains(uid);

                  void toggleSelection() {
                    HapticFeedback.selectionClick();
                    setState(() {
                      if (isSelected) {
                        _selectedUsers.remove(uid);
                      } else {
                        _selectedUsers.add(uid);
                      }
                    });
                  }

                  return Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                    child: InkWell(
                      borderRadius: BorderRadius.circular(15),
                      onTap: toggleSelection,
                      child: Container(
                        decoration: BoxDecoration(
                          borderRadius: BorderRadius.circular(15),
                          color: c.cardColor,
                          border: Border.all(
                            color: isSelected
                                ? kPrimaryVariant
                                : c.border.withValues(alpha: 0.6),
                          ),
                        ),
                        width: double.infinity,
                        height: 62,
                        padding: const EdgeInsets.symmetric(horizontal: 10),
                        child: Row(
                          children: [
                            UserAvatar(
                              imageUrl: pic,
                              size: 44,
                              borderRadius: 12,
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    name,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      fontWeight: FontWeight.w600,
                                      fontSize: 15,
                                    ),
                                  ),
                                  Text(
                                    uid,
                                    overflow: TextOverflow.ellipsis,
                                    style: GoogleFonts.josefinSans(
                                      color: kTextSecondary,
                                      fontSize: 12,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            Checkbox(
                              activeColor:
                                  const Color.fromARGB(255, 79, 182, 82),
                              value: isSelected,
                              onChanged: (_) => toggleSelection(),
                            ),
                          ],
                        ),
                      ),
                    ),
                  );
                },
              ),
          ],
        ),
      ),
    );
  }
}
