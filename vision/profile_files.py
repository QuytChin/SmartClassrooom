"""Constrained, retryable cleanup of local biometric files."""
from pathlib import Path


def profile_paths(root, student_id):
    if not student_id or any(not (c.isalnum() or c in '-_') for c in student_id):
        raise ValueError('MSSV phải chỉ chứa chữ, số, dấu - hoặc _ để quản lý ảnh an toàn.')
    root = Path(root).resolve()
    paths = (root / f'{student_id}.jpg', root / student_id)
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Đường dẫn ảnh nằm ngoài thư mục cho phép.')
        if path.resolve() == root:
            raise ValueError('Không được thao tác thư mục gốc.')
    return paths


def delete_profile_files(root, student_id):
    preview, directory = profile_paths(root, student_id)
    if directory.exists():
        # Refuse unexpected data rather than removing arbitrary local artifacts.
        children = list(directory.iterdir())
        if any(p.is_symlink() or not p.is_file() or not p.name.startswith('pose_') or p.suffix != '.jpg'
               for p in children):
            raise OSError('Thư mục ảnh chứa file không thuộc mẫu tư thế; cần kiểm tra trước khi thử lại.')
        for child in children:
            if not child.resolve().is_relative_to(directory.resolve()):
                raise ValueError('Đường dẫn mẫu không hợp lệ.')
            child.unlink()
        directory.rmdir()
    preview.unlink(missing_ok=True)


def rename_profile_files(root, old_id, new_id):
    """Never overwrite an existing local file; compensate partial moves on error."""
    if old_id == new_id:
        return
    old_paths=profile_paths(root,old_id)
    new_paths=profile_paths(root,new_id)
    if any(p.exists() for p in new_paths):
        raise OSError('Đường dẫn ảnh MSSV mới đã tồn tại; chưa thay đổi hồ sơ.')
    moved=[]
    try:
        for old,new in zip(old_paths,new_paths):
            if old.exists():
                old.rename(new)
                moved.append((old,new))
    except OSError:
        for old,new in reversed(moved):
            new.rename(old)
        raise
