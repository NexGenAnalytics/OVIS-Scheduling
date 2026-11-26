def family_of(name: str) -> str:
  print(name)
  """Problem-name prefix before the first size token, e.g. lj_base_256k_160k_seed -> lj_base."""
  prefix = []
  for token in name.split("_"):
    if token[:1].isdigit(): break
    prefix.append(token)
  return "_".join(prefix) or name
