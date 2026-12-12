"""Short paraphrases, not full copyrighted prompts/source passages or scoring rules.

Prompt provenance: ASAP-AES official competition and Appendix B (pp. 50–62) of
https://project-archive.inf.ed.ac.uk/msc/20236741/msc_proj.pdf
Source-dependent responses require the original reading; summaries do not replace it.
"""
SOURCE_URL = 'https://project-archive.inf.ed.ac.uk/msc/20236741/msc_proj.pdf#page=55'
PROMPTS = {
    1: ('Ảnh hưởng máy tính', "Argue a position on computers' effects in a newspaper letter."),
    2: ('Kiểm duyệt thư viện', 'Defend your position on removing offensive material from libraries.'),
    3: ('Người đi xe đạp', "Explain the setting's impact on the cyclist."),
    4: ('Kết truyện Winter Hibiscus', "Explain Saeng's decision at the story's ending."),
    5: ('Hồi ký và gia đình', "Explain the memoir's mood using textual evidence."),
    6: ('Khí cầu và Empire State', 'Explain barriers to docking airships at the skyscraper.'),
    7: ('Lòng kiên nhẫn', 'Narrate an experience involving patience.'),
    8: ('Câu chuyện tiếng cười', 'Narrate a real experience involving laughter.'),
}


def prompt_info(essay_set):
    title, summary = PROMPTS[essay_set]
    return {'title': title, 'summary': summary, 'source_required': essay_set in (3,4,5,6),
            'source_url': SOURCE_URL, 'example_file': f'set-{essay_set}.txt'}
