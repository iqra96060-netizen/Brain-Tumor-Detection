bg_b64 = get_base64_image("clinic.webp")
bg_layer = (
    f'url("data:image/webp;base64,{bg_b64}")'
    if bg_b64
    else "linear-gradient(135deg, #07111a 0%, #0f293a 100%)"
)
