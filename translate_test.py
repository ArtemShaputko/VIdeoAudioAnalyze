import argostranslate.translate as translate

from_code = "ru"
to_code = "en"

translation = translate.get_translation_from_codes(from_code=from_code, to_code=to_code)

# Translate
translatedText = translation.hypotheses("человек", 10)
print(translatedText)
# '¡Hola Mundo!'