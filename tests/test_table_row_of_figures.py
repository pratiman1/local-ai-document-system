from exporters.text_sharing import share_table_rows


def test_words_read_beside_a_row_of_figures_do_not_stop_the_pdf():
    def cell(rid, text, x):
        return {"region_id": rid, "text": text, "bbox": [x, 100, x + 40, 112]}

    shares, left = share_table_rows(
        [["भारत | 12 | 14", "शेष विश्व | 9"]],
        [[cell("a", "India", 0), cell("b", "12", 50), cell("c", "14", 100)], [cell("d", "7", 0), cell("e", "8", 50), cell("f", "9", 100)]],
    )
    assert shares["a"] == "भारत"
    assert any("शेष विश्व" in line for block in left for line in block)
